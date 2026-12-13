import { useEffect, useMemo } from 'react';
import type { LibraryLayout } from '../../types/layout.ts';
import { type LibraryMaterials, repeatedPlane } from './materials.ts';
import { Box } from './Primitives.tsx';

/** 床板・漆喰の模様 1 枚が覆う長さ */
const FLOOR_TILE_M = 2.4;
const PLASTER_TILE_M = 2.2;
const BEAM_SPACING_M = 1.6;
const BEAM_SIZE_M = { width: 0.16, height: 0.14 };
const DOOR_HEIGHT_M = 2.1;
const WINDOW = { width_m: 0.9, height_m: 1.1, sill_m: 1.0, offset_from_door_m: 1.6, frame_m: 0.06 };
const WALL_SHADOW_DEPTH_M = 0.6;

interface WallSpec {
  key: string;
  length_m: number;
  position: [number, number, number];
  rotation_y_rad: number;
}

/** 床・壁・天井（梁つき）・入口の扉と窓、壁際の床に落ちる暗がり */
export function Room({ layout, materials }: { layout: LibraryLayout; materials: LibraryMaterials }) {
  const { width_m, depth_m, height_m } = layout.room;
  const half_width_m = width_m / 2;
  const half_depth_m = depth_m / 2;
  const walls: WallSpec[] = [
    { key: 'north', length_m: width_m, position: [0, height_m / 2, -half_depth_m], rotation_y_rad: 0 },
    { key: 'south', length_m: width_m, position: [0, height_m / 2, half_depth_m], rotation_y_rad: Math.PI },
    { key: 'east', length_m: depth_m, position: [half_width_m, height_m / 2, 0], rotation_y_rad: -Math.PI / 2 },
    { key: 'west', length_m: depth_m, position: [-half_width_m, height_m / 2, 0], rotation_y_rad: Math.PI / 2 },
  ];
  const geometries = useMemo(
    () => ({
      floor: repeatedPlane(width_m, depth_m, width_m / FLOOR_TILE_M, depth_m / FLOOR_TILE_M),
      wide_wall: repeatedPlane(width_m, height_m, width_m / PLASTER_TILE_M, 1),
      deep_wall: repeatedPlane(depth_m, height_m, depth_m / PLASTER_TILE_M, 1),
    }),
    [width_m, depth_m, height_m],
  );
  useEffect(
    () => () => {
      for (const geometry of Object.values(geometries)) geometry.dispose();
    },
    [geometries],
  );
  const beam_count = Math.floor(depth_m / BEAM_SPACING_M);
  const window_x_list = [-1, 1].map((side) => layout.entrance.x_m + side * WINDOW.offset_from_door_m);
  const inner_south_z_m = half_depth_m - 0.01;

  return (
    <group>
      <mesh geometry={geometries.floor} material={materials.floor} rotation={[-Math.PI / 2, 0, 0]} />
      {walls.map((wall) => (
        <mesh
          key={wall.key}
          geometry={wall.length_m === width_m ? geometries.wide_wall : geometries.deep_wall}
          material={materials.plaster}
          position={wall.position}
          rotation={[0, wall.rotation_y_rad, 0]}
        />
      ))}
      {walls.map((wall) => (
        <mesh
          key={`${wall.key}_shadow`}
          material={materials.contactShadow}
          position={[wall.position[0], 0.004, wall.position[2]]}
          rotation={[-Math.PI / 2, 0, wall.rotation_y_rad]}
          renderOrder={1}
        >
          <planeGeometry args={[wall.length_m + 0.6, WALL_SHADOW_DEPTH_M]} />
        </mesh>
      ))}
      <mesh material={materials.ceiling} position={[0, height_m, 0]} rotation={[Math.PI / 2, 0, 0]}>
        <planeGeometry args={[width_m, depth_m]} />
      </mesh>
      {Array.from({ length: beam_count }, (_, index) => {
        const z_m = -half_depth_m + (index + 0.5) * (depth_m / beam_count);
        return (
          <Box
            key={z_m}
            size={[width_m, BEAM_SIZE_M.height, BEAM_SIZE_M.width]}
            position={[0, height_m - BEAM_SIZE_M.height / 2, z_m]}
            material={materials.darkWood}
          />
        );
      })}
      <Box
        size={[layout.entrance.width_m, DOOR_HEIGHT_M, 0.04]}
        position={[layout.entrance.x_m, DOOR_HEIGHT_M / 2, inner_south_z_m - 0.02]}
        material={materials.door}
      />
      <Box
        size={[layout.entrance.width_m + 0.2, 0.1, 0.08]}
        position={[layout.entrance.x_m, DOOR_HEIGHT_M + 0.05, inner_south_z_m - 0.04]}
        material={materials.darkWood}
      />
      <mesh position={[layout.entrance.x_m + layout.entrance.width_m * 0.38, 1.0, inner_south_z_m - 0.06]} material={materials.brass}>
        <sphereGeometry args={[0.03, 12, 12]} />
      </mesh>
      {window_x_list.map((x_m) => (
        <group key={x_m} position={[x_m, WINDOW.sill_m + WINDOW.height_m / 2, inner_south_z_m]}>
          <mesh material={materials.windowGlass} rotation={[0, Math.PI, 0]}>
            <planeGeometry args={[WINDOW.width_m, WINDOW.height_m]} />
          </mesh>
          <Box size={[WINDOW.width_m + WINDOW.frame_m, WINDOW.frame_m, 0.06]} position={[0, WINDOW.height_m / 2, -0.02]} material={materials.darkWood} />
          <Box size={[WINDOW.width_m + WINDOW.frame_m + 0.08, WINDOW.frame_m, 0.12]} position={[0, -WINDOW.height_m / 2, -0.04]} material={materials.darkWood} />
          <Box size={[WINDOW.frame_m, WINDOW.height_m, 0.06]} position={[-WINDOW.width_m / 2, 0, -0.02]} material={materials.darkWood} />
          <Box size={[WINDOW.frame_m, WINDOW.height_m, 0.06]} position={[WINDOW.width_m / 2, 0, -0.02]} material={materials.darkWood} />
          <Box size={[0.03, WINDOW.height_m, 0.04]} position={[0, 0, -0.02]} material={materials.darkWood} />
          <Box size={[WINDOW.width_m, 0.03, 0.04]} position={[0, WINDOW.height_m * 0.15, -0.02]} material={materials.darkWood} />
        </group>
      ))}
    </group>
  );
}
