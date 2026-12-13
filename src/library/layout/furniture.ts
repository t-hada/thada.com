import { Vector3 } from 'three';
import type { FloorStackArea, LibraryLayout, ReadingTableLayout, ShelfLayout, TableLayout } from '../../types/layout.ts';
import { CHAIR, FURNITURE, STACK_PLACEMENT } from '../config.ts';

const UP = new Vector3(0, 1, 0);

/** XZ 平面上の軸平行な矩形（衝突判定用） */
export interface Box2 {
  min_x_m: number;
  max_x_m: number;
  min_z_m: number;
  max_z_m: number;
}

/** 本棚の1段・片面ぶんの陳列列 */
export interface ShelfRow {
  shelf_id: string;
  shelf_index: number;
  bay_index: number;
  level_index: number;
  /** 列の左端（閲覧者から見て）・背板側・棚板上面の点 */
  origin: Vector3;
  /** 左から右へ並べる向き */
  direction: Vector3;
  /** 棚の面から通路へ向かう法線 */
  normal: Vector3;
  length_m: number;
  clear_height_m: number;
  depth_m: number;
  base_y_m: number;
}

/** 平積み・床積みの1山ぶんの置き場 */
export interface StackSpot {
  area_id: string;
  center: Vector3;
  base_y_m: number;
  /** 閲覧者が立つ側への向き。平積みの本の下端がこちらを向く */
  front: Vector3;
}

export function yawDegToRad(yaw_deg: number): number {
  return (yaw_deg * Math.PI) / 180;
}

/** 家具ローカル座標（x: 長さ方向、z: 正面方向）をワールド座標へ変換 */
export function localToWorld(center_x_m: number, center_z_m: number, yaw_rad: number, local: Vector3): Vector3 {
  return local.clone().applyAxisAngle(UP, yaw_rad).add(new Vector3(center_x_m, 0, center_z_m));
}

/** 家具の回転済み外形を包む矩形 */
export function footprintBox(x_m: number, z_m: number, yaw_deg: number, length_m: number, depth_m: number): Box2 {
  const yaw_rad = yawDegToRad(yaw_deg);
  const half_x_m = (Math.abs(Math.cos(yaw_rad)) * length_m + Math.abs(Math.sin(yaw_rad)) * depth_m) / 2;
  const half_z_m = (Math.abs(Math.sin(yaw_rad)) * length_m + Math.abs(Math.cos(yaw_rad)) * depth_m) / 2;
  return { min_x_m: x_m - half_x_m, max_x_m: x_m + half_x_m, min_z_m: z_m - half_z_m, max_z_m: z_m + half_z_m };
}

export interface ShelfFrame {
  bay_count: number;
  bay_length_m: number;
  level_pitch_m: number;
  face_depth_m: number;
}

/** 棚の区画割り（間口の数・段の間隔・片面の奥行き） */
export function shelfFrame(shelf: ShelfLayout): ShelfFrame {
  const board_m = FURNITURE.board_thickness_m;
  const bay_count = Math.max(1, Math.round(shelf.length_m / FURNITURE.bay_target_length_m));
  const bay_length_m = (shelf.length_m - (bay_count + 1) * board_m) / bay_count;
  const level_pitch_m = (shelf.height_m - FURNITURE.plinth_height_m - board_m) / shelf.levels;
  const face_depth_m = shelf.double_sided ? (shelf.depth_m - board_m) / 2 : shelf.depth_m - board_m;
  return { bay_count, bay_length_m, level_pitch_m, face_depth_m };
}

/** 棚1台の全陳列列（両面書架は背面も含む） */
export function shelfRows(shelf: ShelfLayout, shelf_index: number): ShelfRow[] {
  const board_m = FURNITURE.board_thickness_m;
  const frame = shelfFrame(shelf);
  const yaw_rad = yawDegToRad(shelf.yaw_deg);
  const faces = shelf.double_sided ? [1, -1] : [1];
  const back_z_m = shelf.double_sided ? board_m / 2 : -shelf.depth_m / 2 + board_m;
  const rows: ShelfRow[] = [];
  for (const side of faces) {
    const normal = new Vector3(0, 0, side).applyAxisAngle(UP, yaw_rad);
    const direction = new Vector3(side, 0, 0).applyAxisAngle(UP, yaw_rad);
    for (let bay_index = 0; bay_index < frame.bay_count; bay_index += 1) {
      const left_x_m = side * (-shelf.length_m / 2 + board_m + bay_index * (frame.bay_length_m + board_m));
      for (let level_index = 0; level_index < shelf.levels; level_index += 1) {
        const base_y_m = FURNITURE.plinth_height_m + level_index * frame.level_pitch_m + board_m;
        const origin = localToWorld(shelf.x_m, shelf.z_m, yaw_rad, new Vector3(left_x_m, 0, side * back_z_m));
        origin.y = base_y_m;
        rows.push({
          shelf_id: shelf.id,
          shelf_index,
          bay_index,
          level_index,
          origin,
          direction,
          normal,
          length_m: frame.bay_length_m,
          clear_height_m: frame.level_pitch_m - board_m,
          depth_m: frame.face_depth_m,
          base_y_m,
        });
      }
    }
  }
  return rows;
}

/** 平積み台の置き場。中央から外側へ向かう順に並べる */
export function tableSpots(table: TableLayout): StackSpot[] {
  const yaw_rad = yawDegToRad(table.yaw_deg);
  const spacing_m = STACK_PLACEMENT.stack_spacing_m;
  const column_count = Math.max(1, Math.floor((table.length_m - 0.06) / spacing_m));
  const row_count = Math.max(1, Math.floor((table.depth_m - 0.04) / 0.22));
  const column_order = centerOutOrder(column_count);
  const front = new Vector3(0, 0, 1).applyAxisAngle(UP, yaw_rad);
  const spots: StackSpot[] = [];
  for (let row_index = 0; row_index < row_count; row_index += 1) {
    const local_z_m = row_count === 1 ? 0 : table.depth_m / 2 - 0.13 - row_index * ((table.depth_m - 0.26) / (row_count - 1));
    for (const column_index of column_order) {
      const local_x_m = (column_index - (column_count - 1) / 2) * spacing_m;
      const center = localToWorld(table.x_m, table.z_m, yaw_rad, new Vector3(local_x_m, 0, local_z_m));
      center.y = table.height_m;
      spots.push({ area_id: table.id, center, base_y_m: table.height_m, front });
    }
  }
  return spots;
}

/** 床積み区画の置き場 */
export function floorSpots(area: FloorStackArea): StackSpot[] {
  const spacing_m = STACK_PLACEMENT.stack_spacing_m;
  const column_count = Math.max(1, Math.floor(area.width_m / spacing_m));
  const row_count = Math.max(1, Math.floor(area.depth_m / spacing_m));
  const spots: StackSpot[] = [];
  for (let row_index = 0; row_index < row_count; row_index += 1) {
    for (let column_index = 0; column_index < column_count; column_index += 1) {
      const center = new Vector3(
        area.x_m + (column_index - (column_count - 1) / 2) * spacing_m,
        0,
        area.z_m + (row_index - (row_count - 1) / 2) * spacing_m,
      );
      spots.push({ area_id: area.id, center, base_y_m: 0, front: new Vector3(0, 0, -1) });
    }
  }
  return spots;
}

function centerOutOrder(count: number): number[] {
  const middle = Math.floor((count - 1) / 2);
  const order = [middle];
  for (let offset = 1; order.length < count; offset += 1) {
    if (middle + offset < count) order.push(middle + offset);
    if (middle - offset >= 0) order.push(middle - offset);
  }
  return order;
}

/** 椅子の中心と向き（座る人が机に向かう向き） */
export interface ChairPlacement {
  x_m: number;
  z_m: number;
  yaw_rad: number;
}

/** 閲覧机の長辺の両側に椅子を並べる */
export function readingTableChairs(table: ReadingTableLayout): ChairPlacement[] {
  const yaw_rad = yawDegToRad(table.yaw_deg);
  const chairs: ChairPlacement[] = [];
  for (const side of [1, -1]) {
    for (let index = 0; index < table.chairs_per_side; index += 1) {
      const local_x_m = ((index + 0.5) / table.chairs_per_side - 0.5) * table.length_m;
      const local_z_m = side * (table.depth_m / 2 + CHAIR.gap_from_table_m + CHAIR.size_m / 2);
      const center = localToWorld(table.x_m, table.z_m, yaw_rad, new Vector3(local_x_m, 0, local_z_m));
      // 椅子の正面（ローカル +z）を机へ向ける
      chairs.push({ x_m: center.x, z_m: center.z, yaw_rad: side > 0 ? yaw_rad + Math.PI : yaw_rad });
    }
  }
  return chairs;
}

/** 通り抜けられない領域（壁・棚・平積み台・閲覧机と椅子・床積み区画） */
export function obstacleBoxes(layout: LibraryLayout): Box2[] {
  const { width_m, depth_m } = layout.room;
  const wall_m = 1;
  const half_width_m = width_m / 2;
  const half_depth_m = depth_m / 2;
  const walls: Box2[] = [
    { min_x_m: -half_width_m - wall_m, max_x_m: half_width_m + wall_m, min_z_m: -half_depth_m - wall_m, max_z_m: -half_depth_m },
    { min_x_m: -half_width_m - wall_m, max_x_m: half_width_m + wall_m, min_z_m: half_depth_m, max_z_m: half_depth_m + wall_m },
    { min_x_m: -half_width_m - wall_m, max_x_m: -half_width_m, min_z_m: -half_depth_m, max_z_m: half_depth_m },
    { min_x_m: half_width_m, max_x_m: half_width_m + wall_m, min_z_m: -half_depth_m, max_z_m: half_depth_m },
  ];
  const furniture = [...layout.shelves, ...layout.tables].map((item) =>
    footprintBox(item.x_m, item.z_m, item.yaw_deg, item.length_m, item.depth_m),
  );
  const readingTables = layout.reading_tables.flatMap((table) => [
    footprintBox(table.x_m, table.z_m, table.yaw_deg, table.length_m, table.depth_m),
    ...readingTableChairs(table).map((chair) => footprintBox(chair.x_m, chair.z_m, 0, CHAIR.size_m, CHAIR.size_m)),
  ]);
  const floorAreas = [layout.tsundoku_area, layout.overflow_area].map((area) =>
    footprintBox(area.x_m, area.z_m, 0, area.width_m, area.depth_m),
  );
  return [...walls, ...furniture, ...readingTables, ...floorAreas];
}
