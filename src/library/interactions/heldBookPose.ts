import { type Camera, Quaternion, Vector3 } from 'three';
import type { Binding } from '../../types/book.ts';
import { coverFacingQuaternion } from '../books/bookFrame.ts';
import { HELD_BOOK } from '../config.ts';

export interface Pose {
  position: Vector3;
  quaternion: Quaternion;
}

export interface HeldBookInput {
  binding: Binding;
  width_m: number;
  distance_m: number;
  /** ドラッグで加えた回転（ワールド空間で左から掛ける） */
  user_rotation: Quaternion;
  /** 表紙の開き具合（0: 閉 〜 1: 開） */
  open_progress: number;
  /** 開いた本をパネルと重ならない位置へずらす量（カメラの右・上方向） */
  open_offset: { right_m: number; up_m: number };
}

/**
 * 手元で本を持つ姿勢
 *
 * 表表紙をカメラへ、天をカメラの上へ向ける。開くほど見開き全体が画面に収まるよう、
 * 少し遠ざけて背の反対側（閉じた本の中心から見開きの中心）へずらし、情報パネルと重ならない側へ寄せる。
 */
export function heldBookPose(camera: Camera, input: HeldBookInput): Pose {
  const forward = camera.getWorldDirection(new Vector3());
  const camera_up = new Vector3(0, 1, 0).applyQuaternion(camera.quaternion);
  const camera_right = new Vector3().crossVectors(forward, camera_up).normalize();
  const quaternion = input.user_rotation
    .clone()
    .multiply(coverFacingQuaternion(input.binding, forward.clone().negate(), camera_up));
  const spine_direction = new Vector3(0, 0, 1).applyQuaternion(quaternion);
  const position = camera.position
    .clone()
    .addScaledVector(forward, input.distance_m + HELD_BOOK.open_extra_distance_m * input.open_progress)
    .addScaledVector(camera_up, -HELD_BOOK.drop_below_eye_m)
    .addScaledVector(spine_direction, (-input.width_m / 2) * input.open_progress)
    .addScaledVector(camera_right, input.open_offset.right_m * input.open_progress)
    .addScaledVector(camera_up, input.open_offset.up_m * input.open_progress);
  return { position, quaternion };
}

export function easeInOut(progress: number): number {
  const clamped = Math.min(1, Math.max(0, progress));
  return clamped * clamped * (3 - 2 * clamped);
}

/** 2つの姿勢の補間 */
export function interpolatePose(from: Pose, to: Pose, progress: number): Pose {
  const eased = easeInOut(progress);
  return {
    position: from.position.clone().lerp(to.position, eased),
    quaternion: from.quaternion.clone().slerp(to.quaternion, eased),
  };
}
