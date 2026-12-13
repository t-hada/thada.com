import type { ShelfLayout, TableLayout } from '../../types/layout.ts';
import { FURNITURE } from '../config.ts';
import { shelfFrame, yawDegToRad } from '../layout/furniture.ts';
import type { LibraryMaterials } from './materials.ts';
import { Box, type BoxProps, ContactShadow } from './Primitives.tsx';

const CORNICE_OVERHANG_M = 0.03;
const CORNICE_HEIGHT_M = 0.06;

/** 本棚1台（背板・台輪・天板の笠木・棚板・仕切り）と足元の影 */
export function Shelf({ shelf, materials }: { shelf: ShelfLayout; materials: LibraryMaterials }) {
  const board_m = FURNITURE.board_thickness_m;
  const frame = shelfFrame(shelf);
  const yaw_rad = yawDegToRad(shelf.yaw_deg);
  const back_z_m = shelf.double_sided ? 0 : -shelf.depth_m / 2 + board_m / 2;
  const parts: BoxProps[] = [
    { size: [shelf.length_m, shelf.height_m, board_m], position: [0, shelf.height_m / 2, back_z_m], material: materials.darkWood },
    { size: [shelf.length_m, FURNITURE.plinth_height_m, shelf.depth_m], position: [0, FURNITURE.plinth_height_m / 2, 0], material: materials.darkWood },
    {
      size: [shelf.length_m + 2 * CORNICE_OVERHANG_M, CORNICE_HEIGHT_M, shelf.depth_m + 2 * CORNICE_OVERHANG_M],
      position: [0, shelf.height_m + CORNICE_HEIGHT_M / 2, 0],
      material: materials.darkWood,
    },
  ];
  for (let divider = 0; divider <= frame.bay_count; divider += 1) {
    const x_m = -shelf.length_m / 2 + board_m / 2 + divider * (frame.bay_length_m + board_m);
    parts.push({ size: [board_m, shelf.height_m, shelf.depth_m], position: [x_m, shelf.height_m / 2, 0], material: materials.wood });
  }
  for (let level = 1; level < shelf.levels; level += 1) {
    const y_m = FURNITURE.plinth_height_m + level * frame.level_pitch_m + board_m / 2;
    parts.push({ size: [shelf.length_m, board_m, shelf.depth_m], position: [0, y_m, 0], material: materials.wood });
  }
  return (
    <>
      <group position={[shelf.x_m, 0, shelf.z_m]} rotation={[0, yaw_rad, 0]}>
        {parts.map((part, index) => (
          <Box key={index} {...part} />
        ))}
      </group>
      <ContactShadow
        x_m={shelf.x_m}
        z_m={shelf.z_m}
        yaw_rad={yaw_rad}
        length_m={shelf.length_m}
        depth_m={shelf.depth_m}
        material={materials.contactShadow}
      />
    </>
  );
}

/** 平積み台（天板・幕板・脚）と足元の影 */
export function Table({ table, materials }: { table: TableLayout; materials: LibraryMaterials }) {
  const top_m = FURNITURE.table_top_thickness_m;
  const leg_m = FURNITURE.table_leg_m;
  const leg_height_m = table.height_m - top_m;
  const leg_x_m = table.length_m / 2 - leg_m;
  const leg_z_m = table.depth_m / 2 - leg_m;
  const yaw_rad = yawDegToRad(table.yaw_deg);
  const legs: [number, number][] = [
    [-leg_x_m, -leg_z_m],
    [leg_x_m, -leg_z_m],
    [-leg_x_m, leg_z_m],
    [leg_x_m, leg_z_m],
  ];
  return (
    <>
      <group position={[table.x_m, 0, table.z_m]} rotation={[0, yaw_rad, 0]}>
        <Box size={[table.length_m, top_m, table.depth_m]} position={[0, table.height_m - top_m / 2, 0]} material={materials.wood} />
        <Box
          size={[table.length_m - 2 * leg_m, 0.12, table.depth_m - 2 * leg_m]}
          position={[0, leg_height_m - 0.06, 0]}
          material={materials.darkWood}
        />
        {legs.map(([x_m, z_m]) => (
          <Box key={`${x_m}:${z_m}`} size={[leg_m, leg_height_m, leg_m]} position={[x_m, leg_height_m / 2, z_m]} material={materials.darkWood} />
        ))}
      </group>
      <ContactShadow x_m={table.x_m} z_m={table.z_m} yaw_rad={yaw_rad} length_m={table.length_m} depth_m={table.depth_m} material={materials.contactShadow} />
    </>
  );
}
