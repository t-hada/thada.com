import { Matrix4, Quaternion, Vector3 } from 'three';
import type { Binding, BookDimensions } from '../../types/book.ts';

/**
 * 本のローカル座標系の定義（面の対応はすべてここで決める）
 *
 * - x 軸: 厚み方向。表表紙は左綴じなら +x、右綴じなら -x 側
 * - y 軸: 天地方向。+y が天
 * - z 軸: 幅方向。+z が背表紙、-z が小口
 *
 * 左綴じの本を表から見ると背が左、右綴じ（縦書きの和書）は背が右に来る。
 */
export interface BookSize {
  thickness_m: number;
  height_m: number;
  width_m: number;
}

export function bookSize(dimensions: BookDimensions): BookSize {
  return {
    thickness_m: dimensions.thickness_mm / 1000,
    height_m: dimensions.height_mm / 1000,
    width_m: dimensions.width_mm / 1000,
  };
}

/** 表表紙が向くローカル x の符号 */
export function frontCoverSign(binding: Binding): 1 | -1 {
  return binding === 'left' ? 1 : -1;
}

/** ローカル軸のワールド方向（右手系）から姿勢を作る */
export function quaternionFromAxes(axis_x: Vector3, axis_y: Vector3, axis_z: Vector3): Quaternion {
  return new Quaternion().setFromRotationMatrix(new Matrix4().makeBasis(axis_x, axis_y, axis_z));
}

/**
 * 表表紙を指定方向へ向け、天を指定方向へ向けた姿勢
 *
 * Args:
 *   binding: 綴じ方向
 *   cover_direction: 表表紙が向くワールド方向（単位ベクトル）
 *   top_direction: 天が向くワールド方向（cover_direction と直交する単位ベクトル）
 */
export function coverFacingQuaternion(binding: Binding, cover_direction: Vector3, top_direction: Vector3): Quaternion {
  const axis_x = cover_direction.clone().multiplyScalar(frontCoverSign(binding));
  const axis_y = top_direction.clone();
  const axis_z = new Vector3().crossVectors(axis_x, axis_y);
  return quaternionFromAxes(axis_x, axis_y, axis_z);
}
