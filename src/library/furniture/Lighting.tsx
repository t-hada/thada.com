import type { Object3D } from 'three';
import type { LibraryLayout } from '../../types/layout.ts';
import { ATMOSPHERE, HELD_BOOK } from '../config.ts';
import type { LibraryMaterials } from './materials.ts';

/** 天井から吊るすランプの位置（部屋の幅・奥行きに対する比率） */
const PENDANT_RATIOS: [number, number][] = [-0.33, 0, 0.33].flatMap((z_ratio) =>
  [-0.27, 0.27].map((x_ratio): [number, number] => [x_ratio, z_ratio]),
);

/** ライトを手元の本の描画レイヤーにも効かせる */
function enableOverlayLayer(light: Object3D) {
  light.layers.enable(HELD_BOOK.overlay_layer);
}

/** 吊りランプ（コード・笠・電球）と、その真下を照らす光 */
function Pendant({ x_m, z_m, ceiling_m, materials }: { x_m: number; z_m: number; ceiling_m: number; materials: LibraryMaterials }) {
  const bulb_y_m = ceiling_m - ATMOSPHERE.pendant_drop_m;
  return (
    <group position={[x_m, 0, z_m]}>
      <mesh position={[0, (ceiling_m + bulb_y_m + 0.1) / 2, 0]} material={materials.darkWood}>
        <cylinderGeometry args={[0.006, 0.006, ceiling_m - bulb_y_m - 0.1, 6]} />
      </mesh>
      <mesh position={[0, bulb_y_m + 0.06, 0]} material={materials.lampShade}>
        <coneGeometry args={[0.24, 0.16, 32, 1, true]} />
      </mesh>
      <mesh position={[0, bulb_y_m, 0]} material={materials.bulb}>
        <sphereGeometry args={[0.05, 16, 12]} />
      </mesh>
      <pointLight
        position={[0, bulb_y_m - 0.08, 0]}
        color={ATMOSPHERE.lamp_color}
        intensity={ATMOSPHERE.pendant_intensity}
        distance={ATMOSPHERE.pendant_distance_m}
        decay={1.3}
        onUpdate={enableOverlayLayer}
      />
    </group>
  );
}

/** 館内の照明と、奥を暗く沈める霧 */
export function Lighting({ layout, materials }: { layout: LibraryLayout; materials: LibraryMaterials }) {
  const { width_m, depth_m, height_m } = layout.room;
  return (
    <>
      <color attach="background" args={[ATMOSPHERE.background_color]} />
      <fog attach="fog" args={[ATMOSPHERE.background_color, ATMOSPHERE.fog_near_m, ATMOSPHERE.fog_far_m]} />
      <hemisphereLight args={['#ffe2b8', '#2a1c12', ATMOSPHERE.hemisphere_intensity]} onUpdate={enableOverlayLayer} />
      <ambientLight color="#ffd9a8" intensity={ATMOSPHERE.ambient_intensity} onUpdate={enableOverlayLayer} />
      {PENDANT_RATIOS.map(([x_ratio, z_ratio]) => (
        <Pendant key={`${x_ratio}:${z_ratio}`} x_m={width_m * x_ratio} z_m={depth_m * z_ratio} ceiling_m={height_m} materials={materials} />
      ))}
    </>
  );
}
