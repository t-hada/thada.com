import { Quaternion, Vector3 } from 'three';
import type { DisplayType, LibraryBook } from '../../types/book.ts';
import type { LibraryLayout } from '../../types/layout.ts';
import { bookSize, coverFacingQuaternion, quaternionFromAxes } from '../books/bookFrame.ts';
import { ANIMATION, SHELF_PLACEMENT, STACK_PLACEMENT } from '../config.ts';
import { floorSpots, type ShelfRow, shelfRows, type StackSpot, tableSpots } from './furniture.ts';
import { stableRandom, stableRange } from './stableRandom.ts';

const UP = new Vector3(0, 1, 0);

export type PickupMotion = 'pull' | 'lift';

/** 1冊の館内での置き場所 */
export interface BookPlacement {
  book_id: string;
  display_type: DisplayType;
  /** 本の中心のワールド座標 */
  position: Vector3;
  quaternion: Quaternion;
  pickup: PickupMotion;
  /** 取り出すときに最初に動かす向き（本棚なら棚の法線、平積みなら上） */
  pickup_direction: Vector3;
  pickup_distance_m: number;
}

interface RowState {
  row: ShelfRow;
  cursor_m: number;
  count: number;
  /** 横積みの山（列方向の開始位置・長さ・天面の高さ） */
  lying_stack: { start_m: number; length_m: number; top_m: number } | null;
}

/**
 * 全書籍の配置を決定
 *
 * 入力順（陳列順）に先頭から詰める first-fit なので、末尾に本を足しても既存の本は動かない。
 * 本棚に収まらない本は overflow 区画へ回す。
 *
 * Time: O(N·R)（N は冊数、R は棚の列数） / Space: O(N + R)
 */
export function placeBooks(libraryBooks: LibraryBook[], layout: LibraryLayout): BookPlacement[] {
  const rows = layout.shelves
    .flatMap((shelf, shelf_index) => shelfRows(shelf, shelf_index))
    .sort(compareRowPreference)
    .map((row): RowState => ({ row, cursor_m: SHELF_PLACEMENT.side_margin_m, count: 0, lying_stack: null }));
  const tableSpotList = interleave(layout.tables.map((table) => tableSpots(table)));
  const stackPlacer = {
    face_up: createStackPlacer(tableSpotList, 1),
    tsundoku: createStackPlacer(floorSpots(layout.tsundoku_area), STACK_PLACEMENT.max_books_per_stack),
    overflow: createStackPlacer(floorSpots(layout.overflow_area), STACK_PLACEMENT.max_books_per_stack),
  };

  return libraryBooks.map((libraryBook) => {
    if (libraryBook.display_type === 'shelf') {
      const placement = placeOnShelf(libraryBook, rows);
      if (placement) return placement;
      return stackPlacer.overflow(libraryBook, 'overflow');
    }
    return stackPlacer[libraryBook.display_type](libraryBook, libraryBook.display_type);
  });
}

function compareRowPreference(a: ShelfRow, b: ShelfRow): number {
  const preferred_m = SHELF_PLACEMENT.preferred_row_height_m;
  const distanceA = Math.abs(a.base_y_m + a.clear_height_m / 2 - preferred_m);
  const distanceB = Math.abs(b.base_y_m + b.clear_height_m / 2 - preferred_m);
  if (Math.abs(distanceA - distanceB) > 1e-6) return distanceA - distanceB;
  if (a.shelf_index !== b.shelf_index) return a.shelf_index - b.shelf_index;
  if (a.bay_index !== b.bay_index) return a.bay_index - b.bay_index;
  return a.normal.x + a.normal.z - (b.normal.x + b.normal.z);
}

function placeOnShelf(libraryBook: LibraryBook, rows: RowState[]): BookPlacement | null {
  const id = libraryBook.book.id;
  const size = bookSize(libraryBook.book.dimensions);
  const wantsLying = stableRandom(id, 'lying') < SHELF_PLACEMENT.lying_probability;
  for (const state of rows) {
    if (libraryBook.shelf_id !== null && state.row.shelf_id !== libraryBook.shelf_id) continue;
    if (state.count >= SHELF_PLACEMENT.max_books_per_row) continue;
    const tooTall = size.height_m > state.row.clear_height_m - 0.01;
    const placement = wantsLying || tooTall ? placeLying(libraryBook, state) : placeUpright(libraryBook, state);
    if (placement) {
      state.count += 1;
      return placement;
    }
  }
  return null;
}

function placeUpright(libraryBook: LibraryBook, state: RowState): BookPlacement | null {
  const { row } = state;
  const id = libraryBook.book.id;
  const size = bookSize(libraryBook.book.dimensions);
  const gap_m = stableRange(id, 'gap', SHELF_PLACEMENT.gap_min_m, SHELF_PLACEMENT.gap_max_m);
  const leans = stableRandom(id, 'lean') < SHELF_PLACEMENT.lean_probability && state.count > 0;
  const lean_rad = leans ? stableRange(id, 'lean_angle', 0.4, 1) * SHELF_PLACEMENT.lean_max_rad : 0;
  const start_m = state.cursor_m + gap_m;
  // 傾いた本は左隣にもたれ、右下の角までを占有する
  const end_m = start_m + size.thickness_m * Math.cos(lean_rad) + size.height_m * Math.sin(lean_rad);
  if (end_m > row.length_m - SHELF_PLACEMENT.side_margin_m) return null;

  const along_m = end_m - (size.thickness_m / 2) * Math.cos(lean_rad) - (size.height_m / 2) * Math.sin(lean_rad);
  const up_m = -(size.thickness_m / 2) * Math.sin(lean_rad) + (size.height_m / 2) * Math.cos(lean_rad);
  const out_m = size.width_m / 2 + stableRange(id, 'front', 0, SHELF_PLACEMENT.front_jitter_m);
  const position = row.origin
    .clone()
    .addScaledVector(row.direction, along_m)
    .addScaledVector(UP, up_m)
    .addScaledVector(row.normal, out_m);
  const quaternion = quaternionFromAxes(row.direction, UP, row.normal).multiply(
    new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), lean_rad),
  );
  state.cursor_m = end_m;
  state.lying_stack = null;
  return shelfPlacement(libraryBook, position, quaternion, row, size.width_m);
}

function placeLying(libraryBook: LibraryBook, state: RowState): BookPlacement | null {
  const { row } = state;
  const id = libraryBook.book.id;
  const size = bookSize(libraryBook.book.dimensions);
  const stack = state.lying_stack;
  let start_m: number;
  let bottom_m: number;
  if (stack && stack.top_m + size.thickness_m < row.clear_height_m && size.height_m <= stack.length_m + 0.03) {
    start_m = stack.start_m + stableRange(id, 'lying_shift', -0.006, 0.006);
    bottom_m = stack.top_m;
  } else {
    start_m = state.cursor_m + SHELF_PLACEMENT.gap_max_m;
    bottom_m = 0;
  }
  const end_m = start_m + size.height_m;
  if (end_m > row.length_m - SHELF_PLACEMENT.side_margin_m) return null;
  if (bottom_m + size.thickness_m > row.clear_height_m) return null;

  const position = row.origin
    .clone()
    .addScaledVector(row.direction, start_m + size.height_m / 2)
    .addScaledVector(UP, bottom_m + size.thickness_m / 2)
    .addScaledVector(row.normal, size.width_m / 2 + stableRange(id, 'front', 0, SHELF_PLACEMENT.front_jitter_m));
  // 背表紙を手前に向けたまま天を右へ倒す
  const quaternion = quaternionFromAxes(row.direction, UP, row.normal).multiply(
    new Quaternion().setFromAxisAngle(new Vector3(0, 0, 1), -Math.PI / 2),
  );
  const stack_start_m = stack && bottom_m > 0 ? stack.start_m : start_m;
  const stack_length_m = stack && bottom_m > 0 ? stack.length_m : size.height_m;
  state.lying_stack = { start_m: stack_start_m, length_m: stack_length_m, top_m: bottom_m + size.thickness_m };
  state.cursor_m = Math.max(state.cursor_m, end_m);
  return shelfPlacement(libraryBook, position, quaternion, row, size.width_m);
}

function shelfPlacement(
  libraryBook: LibraryBook,
  position: Vector3,
  quaternion: Quaternion,
  row: ShelfRow,
  width_m: number,
): BookPlacement {
  return {
    book_id: libraryBook.book.id,
    display_type: 'shelf',
    position,
    quaternion,
    pickup: 'pull',
    pickup_direction: row.normal.clone(),
    pickup_distance_m: width_m + ANIMATION.pull_clearance_m,
  };
}

/**
 * 置き場を順に埋めて本を積む関数を作る
 *
 * 1山に capacity 冊まで積んでから次の山へ進む。全山が埋まったら各山へ均等に積み増す。
 */
function createStackPlacer(spots: StackSpot[], capacity: number) {
  const heights_m = spots.map(() => 0);
  let placed_count = 0;
  return (libraryBook: LibraryBook, display_type: DisplayType): BookPlacement => {
    const spot_count = spots.length;
    const spot_index =
      placed_count < spot_count * capacity
        ? Math.floor(placed_count / capacity)
        : (placed_count - spot_count * capacity) % spot_count;
    placed_count += 1;
    const spot = spots[spot_index] as StackSpot;
    const id = libraryBook.book.id;
    const size = bookSize(libraryBook.book.dimensions);
    const jitter = STACK_PLACEMENT.offset_jitter_m;
    const position = spot.center.clone().add(
      new Vector3(stableRange(id, 'stack_x', -jitter, jitter), 0, stableRange(id, 'stack_z', -jitter, jitter)),
    );
    position.y = spot.base_y_m + (heights_m[spot_index] ?? 0) + size.thickness_m / 2;
    heights_m[spot_index] = (heights_m[spot_index] ?? 0) + size.thickness_m;

    const yaw_rad = stableRange(id, 'stack_yaw', -1, 1) * STACK_PLACEMENT.yaw_jitter_rad;
    const top_direction = spot.front.clone().negate().applyAxisAngle(UP, yaw_rad);
    const quaternion = coverFacingQuaternion(libraryBook.book.binding, UP, top_direction);
    return {
      book_id: id,
      display_type,
      position,
      quaternion,
      pickup: 'lift',
      pickup_direction: UP.clone(),
      pickup_distance_m: ANIMATION.lift_height_m,
    };
  };
}

function interleave<T>(lists: T[][]): T[] {
  const result: T[] = [];
  const longest = Math.max(0, ...lists.map((list) => list.length));
  for (let index = 0; index < longest; index += 1) {
    for (const list of lists) {
      const item = list[index];
      if (item !== undefined) result.push(item);
    }
  }
  return result;
}
