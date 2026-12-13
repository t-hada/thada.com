import { useFrame, useThree } from '@react-three/fiber';
import { useEffect, useMemo, useRef } from 'react';
import { Vector2 } from 'three';
import type { LibraryLayout } from '../../types/layout.ts';
import { PLAYER } from '../config.ts';
import { obstacleBoxes, yawDegToRad } from '../layout/furniture.ts';
import type { InteractionStore, MoveInput } from '../interactions/interactionStore.ts';
import { moveWithCollision } from '../physics/collision.ts';

const FORWARD_KEYS = new Set(['KeyW', 'ArrowUp']);
const BACKWARD_KEYS = new Set(['KeyS', 'ArrowDown']);
const LEFT_KEYS = new Set(['KeyA', 'ArrowLeft']);
const RIGHT_KEYS = new Set(['KeyD', 'ArrowRight']);
const RUN_KEYS = new Set(['ShiftLeft', 'ShiftRight']);
const MOVEMENT_KEYS = new Set([...FORWARD_KEYS, ...BACKWARD_KEYS, ...LEFT_KEYS, ...RIGHT_KEYS]);

function anyPressed(pressed: Set<string>, keys: Set<string>): boolean {
  for (const key of keys) if (pressed.has(key)) return true;
  return false;
}

interface FirstPersonControlsProps {
  layout: LibraryLayout;
  store: InteractionStore;
  moveInput: MoveInput;
}

/**
 * 一人称視点の移動と見回し
 *
 * キーボード（WASD / 方向キー）か画面上のスティックで歩き、館内をドラッグ（スワイプ）して見回す。
 * 本を手に取っている間と休憩中はカメラを止める。
 */
export function FirstPersonControls({ layout, store, moveInput }: FirstPersonControlsProps) {
  const { camera, gl } = useThree();
  const boxes = useMemo(() => obstacleBoxes(layout), [layout]);
  const pressed = useRef(new Set<string>());
  const look = useRef({ yaw_rad: yawDegToRad(layout.spawn.yaw_deg), pitch_rad: 0 });
  const velocity = useRef(new Vector2(0, 0));

  useEffect(() => {
    camera.rotation.order = 'YXZ';
    camera.position.set(layout.spawn.x_m, PLAYER.eye_height_m, layout.spawn.z_m);
    camera.rotation.set(0, look.current.yaw_rad, 0);
  }, [camera, layout]);

  useEffect(() => {
    const canvas = gl.domElement;
    let drag: { pointer_id: number; x_px: number; y_px: number; grab: boolean } | null = null;
    const canLook = () => {
      const state = store.getState();
      return state.mode === 'exploring' && !state.paused;
    };

    const onKeyDown = (event: KeyboardEvent) => {
      pressed.current.add(event.code);
      if (MOVEMENT_KEYS.has(event.code) && store.getState().mode === 'exploring') event.preventDefault();
    };
    const onKeyUp = (event: KeyboardEvent) => pressed.current.delete(event.code);
    const pause = () => {
      pressed.current.clear();
      drag = null;
      store.setPaused(true);
    };
    const onVisibilityChange = () => {
      if (document.hidden) pause();
    };
    const onPointerDown = (event: PointerEvent) => {
      if (!canLook() || (event.pointerType === 'mouse' && event.button !== 0)) return;
      drag = { pointer_id: event.pointerId, x_px: event.clientX, y_px: event.clientY, grab: event.pointerType !== 'mouse' };
    };
    const onPointerMove = (event: PointerEvent) => {
      if (!drag || drag.pointer_id !== event.pointerId || !canLook()) return;
      // マウスは視線がドラッグ方向へ、タッチは景色を掴んで動かす向きに回る
      const sign = drag.grab ? -1 : 1;
      const delta_x_px = event.clientX - drag.x_px;
      const delta_y_px = event.clientY - drag.y_px;
      drag = { ...drag, x_px: event.clientX, y_px: event.clientY };
      look.current.yaw_rad -= sign * delta_x_px * PLAYER.drag_look_rad_per_px;
      look.current.pitch_rad = Math.max(
        -PLAYER.pitch_limit_rad,
        Math.min(PLAYER.pitch_limit_rad, look.current.pitch_rad - sign * delta_y_px * PLAYER.drag_look_rad_per_px),
      );
    };
    const onPointerEnd = (event: PointerEvent) => {
      if (drag?.pointer_id === event.pointerId) drag = null;
    };
    window.addEventListener('keydown', onKeyDown);
    window.addEventListener('keyup', onKeyUp);
    window.addEventListener('blur', pause);
    document.addEventListener('visibilitychange', onVisibilityChange);
    canvas.addEventListener('pointerdown', onPointerDown);
    window.addEventListener('pointermove', onPointerMove);
    window.addEventListener('pointerup', onPointerEnd);
    window.addEventListener('pointercancel', onPointerEnd);
    return () => {
      window.removeEventListener('keydown', onKeyDown);
      window.removeEventListener('keyup', onKeyUp);
      window.removeEventListener('blur', pause);
      document.removeEventListener('visibilitychange', onVisibilityChange);
      canvas.removeEventListener('pointerdown', onPointerDown);
      window.removeEventListener('pointermove', onPointerMove);
      window.removeEventListener('pointerup', onPointerEnd);
      window.removeEventListener('pointercancel', onPointerEnd);
    };
  }, [gl, store]);

  useFrame((_, delta_s) => {
    const step_s = Math.min(delta_s, 0.05);
    const state = store.getState();
    const active = state.mode === 'exploring' && !state.paused;
    const keys = pressed.current;
    const key_forward = Number(anyPressed(keys, FORWARD_KEYS)) - Number(anyPressed(keys, BACKWARD_KEYS));
    const key_right = Number(anyPressed(keys, RIGHT_KEYS)) - Number(anyPressed(keys, LEFT_KEYS));
    const input_forward = active ? Math.max(-1, Math.min(1, key_forward + moveInput.forward)) : 0;
    const input_right = active ? Math.max(-1, Math.min(1, key_right + moveInput.right)) : 0;
    // スティックの倒し具合は速さに残し、斜め入力だけ長さ 1 に収める
    const input_length = Math.max(1, Math.hypot(input_forward, input_right));
    const speed_m_per_s = anyPressed(keys, RUN_KEYS) ? PLAYER.run_speed_m_per_s : PLAYER.walk_speed_m_per_s;
    const { yaw_rad } = look.current;
    // yaw=0 で -z を向く three.js のカメラ規約に合わせる
    const forward_x = -Math.sin(yaw_rad);
    const forward_z = -Math.cos(yaw_rad);
    const target_x = ((input_forward * forward_x - input_right * forward_z) / input_length) * speed_m_per_s;
    const target_z = ((input_forward * forward_z + input_right * forward_x) / input_length) * speed_m_per_s;
    const blend = 1 - Math.exp(-PLAYER.acceleration_per_s * step_s);
    velocity.current.x += (target_x - velocity.current.x) * blend;
    velocity.current.y += (target_z - velocity.current.y) * blend;

    if (velocity.current.lengthSq() > 1e-6) {
      const next = moveWithCollision(
        { x_m: camera.position.x, z_m: camera.position.z },
        velocity.current.x * step_s,
        velocity.current.y * step_s,
        PLAYER.radius_m,
        boxes,
      );
      camera.position.x = next.x_m;
      camera.position.z = next.z_m;
    }
    if (state.mode === 'exploring') camera.rotation.set(look.current.pitch_rad, yaw_rad, 0);
  });

  return null;
}
