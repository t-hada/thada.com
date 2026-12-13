import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PLAYER } from '../src/library/config.ts';
import { obstacleBoxes } from '../src/library/layout/furniture.ts';
import { moveWithCollision, type PointXZ } from '../src/library/physics/collision.ts';
import { loadBookDataSet } from '../src/lib/loadBookData.ts';

const { layout } = loadBookDataSet();
const boxes = obstacleBoxes(layout);
const step_s = 1 / 60;

/** 目標点へ歩き続け、到達できたかを返す */
function walkTo(start: PointXZ, target: PointXZ, max_steps = 2000): PointXZ {
  let position = start;
  for (let step = 0; step < max_steps; step += 1) {
    const offset_x_m = target.x_m - position.x_m;
    const offset_z_m = target.z_m - position.z_m;
    const distance_m = Math.hypot(offset_x_m, offset_z_m);
    if (distance_m < 0.02) break;
    const move_m = Math.min(distance_m, PLAYER.walk_speed_m_per_s * step_s);
    position = moveWithCollision(
      position,
      (offset_x_m / distance_m) * move_m,
      (offset_z_m / distance_m) * move_m,
      PLAYER.radius_m,
      boxes,
    );
  }
  return position;
}

test('中央書架の周囲を一周できる', () => {
  // 入口から東の通路へ出て、中央書架の周りを一周し、閲覧机の南側を通って入口へ戻る
  const waypoints: PointXZ[] = [
    { x_m: 1.7, z_m: 3.5 },
    { x_m: 1.7, z_m: -2.4 },
    { x_m: -1.7, z_m: -2.4 },
    { x_m: -1.7, z_m: 3.5 },
    { x_m: 0, z_m: 3.65 },
  ];
  let position: PointXZ = { x_m: layout.spawn.x_m, z_m: layout.spawn.z_m };
  for (const waypoint of waypoints) {
    position = walkTo(position, waypoint);
    assert.ok(
      Math.hypot(position.x_m - waypoint.x_m, position.z_m - waypoint.z_m) < 0.05,
      `(${waypoint.x_m}, ${waypoint.z_m}) に到達できない: (${position.x_m.toFixed(2)}, ${position.z_m.toFixed(2)})`,
    );
  }
});

test('館の外と家具の中には入れない', () => {
  const half_width_m = layout.room.width_m / 2;
  const half_depth_m = layout.room.depth_m / 2;
  const spawn: PointXZ = { x_m: layout.spawn.x_m, z_m: layout.spawn.z_m };
  const outside = walkTo(spawn, { x_m: 0, z_m: half_depth_m + 3 });
  assert.ok(outside.z_m <= half_depth_m - PLAYER.radius_m + 1e-6, `入口から外へ出た: z=${outside.z_m}`);
  const intoTable = walkTo(spawn, { x_m: 0, z_m: 0 });
  assert.ok(intoTable.z_m > 2.85, `閲覧机を通り抜けた: z=${intoTable.z_m}`);
  const intoShelf = walkTo({ x_m: 1.7, z_m: 0 }, { x_m: 0, z_m: 0 });
  assert.ok(intoShelf.x_m > 0.9, `中央の平積み台・書架を通り抜けた: x=${intoShelf.x_m}`);
  const intoWall = walkTo({ x_m: 1.7, z_m: 0 }, { x_m: half_width_m + 2, z_m: 0 });
  assert.ok(intoWall.x_m < 2.4, `東側の平積み台を通り抜けた: x=${intoWall.x_m}`);
});
