import { useFrame, useThree } from '@react-three/fiber';
import { useCallback, useEffect, useMemo, useRef } from 'react';
import { type Object3D, Quaternion, Raycaster, Vector2, Vector3 } from 'three';
import type { LibraryBook } from '../../types/book.ts';
import { bookSize, frontCoverSign } from '../books/bookFrame.ts';
import { type BookHandles, BookMesh } from '../books/BookMesh.tsx';
import { createPageEdgeTexture } from '../books/bookTextures.ts';
import { ANIMATION, HELD_BOOK, SELECTION } from '../config.ts';
import type { BookPlacement } from '../layout/placement.ts';
import { easeInOut, heldBookPose, interpolatePose, type Pose } from './heldBookPose.ts';
import type { InteractionMode, InteractionStore } from './interactionStore.ts';

const HOVER_NUDGE_M = 0.012;

interface Motion {
  mode: InteractionMode;
  started_s: number;
  /** 現在の区間の開始姿勢 */
  from: Pose;
  open_progress: number;
  /** 返却時、表紙を閉じ終えて移動を始めた時刻 */
  return_move_started_s: number | null;
  /** 最前面レイヤーで描いているか */
  in_overlay: boolean;
}

function setBookLayer(handle: BookHandles, layer: number): void {
  handle.group.traverse((object) => object.layers.set(layer));
}

interface BookInteractionProps {
  libraryBooks: LibraryBook[];
  placements: BookPlacement[];
  store: InteractionStore;
}

function findBookId(object: Object3D | null): string | null {
  for (let current = object; current; current = current.parent) {
    const book_id = current.userData['book_id'];
    if (typeof book_id === 'string') return book_id;
  }
  return null;
}

/**
 * 館内の全書籍の描画と、選ぶ・取り出す・手元で回す・開く・戻すの一連の動き
 */
export function BookInteraction({ libraryBooks, placements, store }: BookInteractionProps) {
  const { camera, gl, scene } = useThree();
  const portrait = useThree((state) => state.size.height > state.size.width);
  const pageEdgeTexture = useMemo(() => createPageEdgeTexture(), []);
  const handles = useRef(new Map<string, BookHandles>());
  const placementById = useMemo(() => new Map(placements.map((placement) => [placement.book_id, placement])), [placements]);
  const libraryBookById = useMemo(() => new Map(libraryBooks.map((libraryBook) => [libraryBook.book.id, libraryBook])), [libraryBooks]);
  const raycaster = useMemo(() => {
    const instance = new Raycaster();
    instance.far = SELECTION.max_distance_m;
    return instance;
  }, []);
  const motion = useRef<Motion | null>(null);
  const userRotation = useRef(new Quaternion());
  const holdDistance = useRef<number>(HELD_BOOK.distance_m);
  const nudgedBookId = useRef<string | null>(null);
  /** マウスが館内のどこを指しているか（正規化デバイス座標）。タッチ操作中は null */
  const pointerNdc = useRef<Vector2 | null>(null);

  const onReady = useCallback((book_id: string, handle: BookHandles | null) => {
    if (handle) handles.current.set(book_id, handle);
    else handles.current.delete(book_id);
  }, []);

  useEffect(() => () => pageEdgeTexture.dispose(), [pageEdgeTexture]);

  /** 画面上の点の先にある本（館内の物に遮られたら null） */
  const bookAt = useCallback(
    (ndc: Vector2): string | null => {
      raycaster.setFromCamera(ndc, camera);
      const [hit] = raycaster.intersectObject(scene, true);
      return hit ? findBookId(hit.object) : null;
    },
    [camera, raycaster, scene],
  );

  useEffect(() => {
    const canvas = gl.domElement;
    let press: { pointer_id: number; x_px: number; y_px: number; travel_px: number } | null = null;
    const toNdc = (event: PointerEvent) => {
      const rect = canvas.getBoundingClientRect();
      return new Vector2(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    };
    const takeBook = (book_id: string) => {
      userRotation.current.identity();
      holdDistance.current = HELD_BOOK.distance_m;
      store.transition('taking', book_id);
    };

    const onPointerDown = (event: PointerEvent) => {
      if (store.getState().paused || (event.pointerType === 'mouse' && event.button !== 0)) return;
      press = { pointer_id: event.pointerId, x_px: event.clientX, y_px: event.clientY, travel_px: 0 };
      canvas.setPointerCapture(event.pointerId);
    };
    const onPointerMove = (event: PointerEvent) => {
      pointerNdc.current = event.pointerType === 'mouse' ? toNdc(event) : null;
      if (!press || press.pointer_id !== event.pointerId) return;
      const delta_x_px = event.clientX - press.x_px;
      const delta_y_px = event.clientY - press.y_px;
      press = { ...press, x_px: event.clientX, y_px: event.clientY, travel_px: press.travel_px + Math.hypot(delta_x_px, delta_y_px) };
      if (store.getState().mode !== 'holding') return;
      const camera_up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
      const camera_right = new Vector3(1, 0, 0).applyQuaternion(camera.quaternion);
      const yaw = new Quaternion().setFromAxisAngle(camera_up, delta_x_px * HELD_BOOK.rotate_rad_per_px);
      const pitch = new Quaternion().setFromAxisAngle(camera_right, delta_y_px * HELD_BOOK.rotate_rad_per_px);
      userRotation.current.premultiply(yaw).premultiply(pitch);
    };
    const onPointerUp = (event: PointerEvent) => {
      if (!press || press.pointer_id !== event.pointerId) return;
      const was_click = press.travel_px < SELECTION.click_max_travel_px;
      press = null;
      if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
      if (!was_click) return;
      const { mode } = store.getState();
      if (mode === 'exploring') {
        const book_id = bookAt(toNdc(event));
        if (book_id) takeBook(book_id);
      } else if (mode === 'holding' || mode === 'open') {
        store.transition(mode === 'open' ? 'holding' : 'open');
      }
    };
    const onPointerLeave = () => {
      pointerNdc.current = null;
    };
    const onWheel = (event: WheelEvent) => {
      const { mode } = store.getState();
      if (mode !== 'holding' && mode !== 'open') return;
      event.preventDefault();
      holdDistance.current = Math.min(
        HELD_BOOK.max_distance_m,
        Math.max(HELD_BOOK.min_distance_m, holdDistance.current + event.deltaY * HELD_BOOK.zoom_m_per_wheel_unit),
      );
    };
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code === 'Escape') store.transition('returning');
    };
    canvas.addEventListener('pointerdown', onPointerDown);
    canvas.addEventListener('pointermove', onPointerMove);
    canvas.addEventListener('pointerup', onPointerUp);
    canvas.addEventListener('pointercancel', onPointerUp);
    canvas.addEventListener('pointerleave', onPointerLeave);
    canvas.addEventListener('wheel', onWheel, { passive: false });
    window.addEventListener('keydown', onKeyDown);
    return () => {
      canvas.removeEventListener('pointerdown', onPointerDown);
      canvas.removeEventListener('pointermove', onPointerMove);
      canvas.removeEventListener('pointerup', onPointerUp);
      canvas.removeEventListener('pointercancel', onPointerUp);
      canvas.removeEventListener('pointerleave', onPointerLeave);
      canvas.removeEventListener('wheel', onWheel);
      window.removeEventListener('keydown', onKeyDown);
    };
  }, [bookAt, camera, gl, store]);

  const restoreNudge = useCallback(() => {
    const book_id = nudgedBookId.current;
    if (!book_id) return;
    const placement = placementById.get(book_id);
    const handle = handles.current.get(book_id);
    if (placement && handle) handle.group.position.copy(placement.position);
    nudgedBookId.current = null;
  }, [placementById]);

  /** カーソルの先の本を少し手前に出して、手に取れることを示す */
  const updateHover = useCallback(() => {
    const ndc = pointerNdc.current;
    const hovered = ndc && !store.getState().paused ? bookAt(ndc) : null;
    if (hovered !== nudgedBookId.current) {
      restoreNudge();
      const placement = hovered ? placementById.get(hovered) : undefined;
      const handle = hovered ? handles.current.get(hovered) : undefined;
      if (hovered && placement && handle) {
        const nudge_m = placement.pickup === 'pull' ? HOVER_NUDGE_M : HOVER_NUDGE_M / 2;
        handle.group.position.copy(placement.position).addScaledVector(placement.pickup_direction, nudge_m);
        nudgedBookId.current = hovered;
      }
      gl.domElement.style.cursor = hovered ? 'pointer' : '';
    }
    store.setHovered(hovered);
  }, [bookAt, gl, placementById, restoreNudge, store]);

  useFrame(({ clock }, delta_s) => {
    const state = store.getState();
    const now_s = clock.getElapsedTime();
    if (state.mode === 'exploring') {
      motion.current = null;
      updateHover();
      return;
    }
    const book_id = state.active_book_id;
    const handle = book_id ? handles.current.get(book_id) : undefined;
    const placement = book_id ? placementById.get(book_id) : undefined;
    const libraryBook = book_id ? libraryBookById.get(book_id) : undefined;
    if (!handle || !placement || !libraryBook) return;
    if (nudgedBookId.current === book_id) nudgedBookId.current = null;

    const current: Pose = { position: handle.group.position.clone(), quaternion: handle.group.quaternion.clone() };
    if (!motion.current || motion.current.mode !== state.mode) {
      motion.current = {
        mode: state.mode,
        started_s: now_s,
        from: current,
        open_progress: motion.current?.open_progress ?? 0,
        return_move_started_s: null,
        in_overlay: motion.current?.in_overlay ?? false,
      };
      if (state.mode === 'open') handle.prepareTitlePage();
    }
    const active = motion.current;
    const elapsed_s = now_s - active.started_s;
    const size = bookSize(libraryBook.book.dimensions);
    const origin: Pose = { position: placement.position, quaternion: placement.quaternion };
    const pickup: Pose = {
      position: placement.position.clone().addScaledVector(placement.pickup_direction, placement.pickup_distance_m),
      quaternion: placement.quaternion,
    };

    const open_target = state.mode === 'open' ? 1 : 0;
    const open_step = delta_s / ANIMATION.open_s;
    active.open_progress =
      open_target > active.open_progress
        ? Math.min(1, active.open_progress + open_step)
        : Math.max(0, active.open_progress - open_step);
    handle.hinge.rotation.y = -frontCoverSign(libraryBook.book.binding) * HELD_BOOK.open_angle_rad * easeInOut(active.open_progress);
    if (state.mode === 'open') userRotation.current.slerp(new Quaternion(), 1 - Math.exp(-6 * delta_s));

    const hand = heldBookPose(camera, {
      binding: libraryBook.book.binding,
      width_m: size.width_m,
      distance_m: holdDistance.current,
      user_rotation: userRotation.current,
      open_progress: easeInOut(active.open_progress),
      open_offset: portrait ? HELD_BOOK.open_offset_portrait : HELD_BOOK.open_offset_landscape,
    });

    let next: Pose;
    let in_overlay = true;
    if (state.mode === 'taking') {
      in_overlay = elapsed_s >= ANIMATION.pull_s;
      next =
        elapsed_s < ANIMATION.pull_s
          ? interpolatePose(active.from, pickup, elapsed_s / ANIMATION.pull_s)
          : interpolatePose(pickup, hand, (elapsed_s - ANIMATION.pull_s) / ANIMATION.to_hand_s);
      if (elapsed_s >= ANIMATION.pull_s + ANIMATION.to_hand_s) store.transition('holding');
    } else if (state.mode === 'returning') {
      if (active.open_progress > 0) {
        next = hand;
      } else {
        if (active.return_move_started_s === null) {
          active.return_move_started_s = now_s;
          active.from = current;
        }
        const move_s = now_s - active.return_move_started_s;
        in_overlay = move_s < ANIMATION.return_to_pull_s;
        next =
          move_s < ANIMATION.return_to_pull_s
            ? interpolatePose(active.from, pickup, move_s / ANIMATION.return_to_pull_s)
            : interpolatePose(pickup, origin, (move_s - ANIMATION.return_to_pull_s) / ANIMATION.return_insert_s);
        if (move_s >= ANIMATION.return_to_pull_s + ANIMATION.return_insert_s) {
          next = { position: origin.position.clone(), quaternion: origin.quaternion.clone() };
          in_overlay = false;
          store.transition('exploring');
        }
      }
    } else {
      // 手元では目標姿勢へ滑らかに追従させる
      const follow = 1 - Math.exp(-14 * delta_s);
      next = {
        position: current.position.lerp(hand.position, follow),
        quaternion: current.quaternion.slerp(hand.quaternion, follow),
      };
    }
    handle.group.position.copy(next.position);
    handle.group.quaternion.copy(next.quaternion);
    if (in_overlay !== active.in_overlay) {
      setBookLayer(handle, in_overlay ? HELD_BOOK.overlay_layer : 0);
      active.in_overlay = in_overlay;
    }
  });

  return (
    <>
      {libraryBooks.map((libraryBook) => {
        const placement = placementById.get(libraryBook.book.id);
        if (!placement) return null;
        return (
          <BookMesh
            key={libraryBook.book.id}
            libraryBook={libraryBook}
            placement={placement}
            pageEdgeTexture={pageEdgeTexture}
            onReady={onReady}
          />
        );
      })}
    </>
  );
}
