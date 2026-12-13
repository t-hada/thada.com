import type { ReadingTableLayout } from '../../types/layout.ts';
import { ATMOSPHERE, CHAIR, FURNITURE } from '../config.ts';
import { type ChairPlacement, readingTableChairs, yawDegToRad } from '../layout/furniture.ts';
import type { LibraryMaterials } from './materials.ts';
import { Box, ContactShadow } from './Primitives.tsx';

const RUG_MARGIN_M = 0.9;
const LEG_M = 0.035;

/** 椅子（座面・背もたれ・脚）。ローカル +z が机の側 */
function Chair({ chair, materials }: { chair: ChairPlacement; materials: LibraryMaterials }) {
  const half_m = CHAIR.size_m / 2 - LEG_M / 2;
  const seat_m = CHAIR.seat_height_m;
  return (
    <>
      <group position={[chair.x_m, 0, chair.z_m]} rotation={[0, chair.yaw_rad, 0]}>
        <Box size={[CHAIR.size_m, 0.04, CHAIR.size_m]} position={[0, seat_m, 0]} material={materials.wood} />
        <Box size={[CHAIR.size_m, CHAIR.back_height_m - seat_m, 0.03]} position={[0, (seat_m + CHAIR.back_height_m) / 2, -half_m]} material={materials.darkWood} />
        {[
          [-half_m, -half_m],
          [half_m, -half_m],
          [-half_m, half_m],
          [half_m, half_m],
        ].map(([x_m, z_m]) => (
          <Box key={`${x_m}:${z_m}`} size={[LEG_M, seat_m, LEG_M]} position={[x_m as number, seat_m / 2, z_m as number]} material={materials.darkWood} />
        ))}
      </group>
      <ContactShadow x_m={chair.x_m} z_m={chair.z_m} yaw_rad={chair.yaw_rad} length_m={CHAIR.size_m} depth_m={CHAIR.size_m} material={materials.contactShadow} />
    </>
  );
}

/** 緑の笠の卓上ランプ（いわゆるバンカーズランプ） */
function DeskLamp({ x_m, z_m, table_height_m, materials }: { x_m: number; z_m: number; table_height_m: number; materials: LibraryMaterials }) {
  const y_m = table_height_m;
  return (
    <group position={[x_m, y_m, z_m]}>
      <mesh position={[0, 0.012, 0]} material={materials.brass}>
        <cylinderGeometry args={[0.07, 0.08, 0.024, 24]} />
      </mesh>
      <mesh position={[0, 0.17, 0]} material={materials.brass}>
        <cylinderGeometry args={[0.008, 0.008, 0.3, 8]} />
      </mesh>
      <mesh position={[0, 0.33, 0]} rotation={[0, 0, Math.PI / 2]} material={materials.lampShade}>
        <cylinderGeometry args={[0.07, 0.07, 0.28, 24, 1, true, 0, Math.PI]} />
      </mesh>
      <mesh position={[0, 0.3, 0]} rotation={[0, 0, Math.PI / 2]} material={materials.bulb}>
        <cylinderGeometry args={[0.012, 0.012, 0.2, 8]} />
      </mesh>
    </group>
  );
}

/** 閲覧机・椅子・卓上ランプ・絨毯 */
export function ReadingTable({ table, materials }: { table: ReadingTableLayout; materials: LibraryMaterials }) {
  const yaw_rad = yawDegToRad(table.yaw_deg);
  const top_m = FURNITURE.table_top_thickness_m;
  const leg_x_m = table.length_m / 2 - 0.06;
  const leg_z_m = table.depth_m / 2 - 0.06;
  const leg_height_m = table.height_m - top_m;
  return (
    <>
      <mesh position={[table.x_m, 0.002, table.z_m]} rotation={[-Math.PI / 2, 0, yaw_rad]} material={materials.rug}>
        <planeGeometry args={[table.length_m + RUG_MARGIN_M, table.depth_m + 2 * RUG_MARGIN_M]} />
      </mesh>
      <group position={[table.x_m, 0, table.z_m]} rotation={[0, yaw_rad, 0]}>
        <Box size={[table.length_m, top_m, table.depth_m]} position={[0, table.height_m - top_m / 2, 0]} material={materials.wood} />
        {[
          [-leg_x_m, -leg_z_m],
          [leg_x_m, -leg_z_m],
          [-leg_x_m, leg_z_m],
          [leg_x_m, leg_z_m],
        ].map(([x_m, z_m]) => (
          <Box key={`${x_m}:${z_m}`} size={[0.06, leg_height_m, 0.06]} position={[x_m as number, leg_height_m / 2, z_m as number]} material={materials.darkWood} />
        ))}
        <DeskLamp x_m={-table.length_m / 4} z_m={0} table_height_m={table.height_m} materials={materials} />
        <DeskLamp x_m={table.length_m / 4} z_m={0} table_height_m={table.height_m} materials={materials} />
      </group>
      <pointLight
        position={[table.x_m, table.height_m + 0.35, table.z_m]}
        color={ATMOSPHERE.lamp_color}
        intensity={ATMOSPHERE.desk_lamp_intensity}
        distance={2.2}
        decay={1.6}
      />
      <ContactShadow x_m={table.x_m} z_m={table.z_m} yaw_rad={yaw_rad} length_m={table.length_m} depth_m={table.depth_m} material={materials.contactShadow} />
      {readingTableChairs(table).map((chair) => (
        <Chair key={`${chair.x_m}:${chair.z_m}`} chair={chair} materials={materials} />
      ))}
    </>
  );
}
