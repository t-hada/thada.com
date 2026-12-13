import type { Material } from 'three';
import { unitBox } from './materials.ts';

export interface BoxProps {
  size: [number, number, number];
  position: [number, number, number];
  material: Material;
}

/** 寸法と位置を指定した直方体（ジオメトリは共有） */
export function Box({ size, position, material }: BoxProps) {
  return <mesh geometry={unitBox} material={material} position={position} scale={size} />;
}

interface ContactShadowProps {
  x_m: number;
  z_m: number;
  yaw_rad: number;
  length_m: number;
  depth_m: number;
  material: Material;
}

/** 家具の足元の床に落ちる影（外形より少し広い柔らかい暗がり） */
export function ContactShadow({ x_m, z_m, yaw_rad, length_m, depth_m, material }: ContactShadowProps) {
  const margin_m = 0.35;
  return (
    <mesh position={[x_m, 0.003, z_m]} rotation={[-Math.PI / 2, 0, yaw_rad]} material={material} renderOrder={1}>
      <planeGeometry args={[length_m + margin_m, depth_m + margin_m]} />
    </mesh>
  );
}
