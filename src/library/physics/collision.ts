import type { Box2 } from '../layout/furniture.ts';

export interface PointXZ {
  x_m: number;
  z_m: number;
}

/**
 * 円（プレイヤー）を矩形群から押し出した位置
 *
 * Time: O(B) / Space: O(1)（B は矩形数）
 */
export function pushOutOfBoxes(point: PointXZ, radius_m: number, boxes: Box2[]): PointXZ {
  let { x_m, z_m } = point;
  for (const box of boxes) {
    const nearest_x_m = Math.min(Math.max(x_m, box.min_x_m), box.max_x_m);
    const nearest_z_m = Math.min(Math.max(z_m, box.min_z_m), box.max_z_m);
    const offset_x_m = x_m - nearest_x_m;
    const offset_z_m = z_m - nearest_z_m;
    const distance_sq = offset_x_m * offset_x_m + offset_z_m * offset_z_m;
    if (distance_sq >= radius_m * radius_m) continue;
    if (distance_sq > 1e-12) {
      const distance_m = Math.sqrt(distance_sq);
      x_m = nearest_x_m + (offset_x_m / distance_m) * radius_m;
      z_m = nearest_z_m + (offset_z_m / distance_m) * radius_m;
      continue;
    }
    // 中心が矩形の内側に入った場合は最も浅い辺から外へ出す
    const exits = [
      { depth_m: x_m - box.min_x_m, x_m: box.min_x_m - radius_m, z_m },
      { depth_m: box.max_x_m - x_m, x_m: box.max_x_m + radius_m, z_m },
      { depth_m: z_m - box.min_z_m, x_m, z_m: box.min_z_m - radius_m },
      { depth_m: box.max_z_m - z_m, x_m, z_m: box.max_z_m + radius_m },
    ];
    const shallowest = exits.reduce((best, exit) => (exit.depth_m < best.depth_m ? exit : best));
    x_m = shallowest.x_m;
    z_m = shallowest.z_m;
  }
  return { x_m, z_m };
}

/**
 * 移動量を軸ごとに適用し、壁沿いに滑るように衝突を解決
 *
 * 1フレームの移動量が半径を超えるとすり抜けうるため、細かく分割して進める。
 *
 * Time: O(S·B) / Space: O(1)（S は分割数）
 */
export function moveWithCollision(
  start: PointXZ,
  delta_x_m: number,
  delta_z_m: number,
  radius_m: number,
  boxes: Box2[],
): PointXZ {
  const step_count = Math.max(1, Math.ceil(Math.hypot(delta_x_m, delta_z_m) / (radius_m * 0.5)));
  let position = start;
  for (let step = 0; step < step_count; step += 1) {
    position = pushOutOfBoxes({ x_m: position.x_m + delta_x_m / step_count, z_m: position.z_m }, radius_m, boxes);
    position = pushOutOfBoxes({ x_m: position.x_m, z_m: position.z_m + delta_z_m / step_count }, radius_m, boxes);
  }
  return position;
}
