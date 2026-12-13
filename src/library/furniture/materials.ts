import { useEffect, useMemo } from 'react';
import { BoxGeometry, MeshBasicMaterial, MeshStandardMaterial, PlaneGeometry } from 'three';
import { ATMOSPHERE } from '../config.ts';
import {
  createContactShadowTexture,
  createFloorTexture,
  createPlasterTexture,
  createRugTexture,
  createWoodTexture,
} from './surfaceTextures.ts';

export const unitBox = new BoxGeometry(1, 1, 1);

/** テクスチャを繰り返し貼るための平面（uv を繰り返し回数ぶん伸ばす） */
export function repeatedPlane(width_m: number, height_m: number, repeat_x: number, repeat_y: number): PlaneGeometry {
  const geometry = new PlaneGeometry(width_m, height_m);
  const uv = geometry.getAttribute('uv');
  for (let index = 0; index < uv.count; index += 1) {
    uv.setXY(index, uv.getX(index) * repeat_x, uv.getY(index) * repeat_y);
  }
  return geometry;
}

export interface LibraryMaterials {
  wood: MeshStandardMaterial;
  darkWood: MeshStandardMaterial;
  floor: MeshStandardMaterial;
  plaster: MeshStandardMaterial;
  ceiling: MeshStandardMaterial;
  door: MeshStandardMaterial;
  brass: MeshStandardMaterial;
  lampShade: MeshStandardMaterial;
  bulb: MeshBasicMaterial;
  windowGlass: MeshBasicMaterial;
  rug: MeshStandardMaterial;
  contactShadow: MeshBasicMaterial;
}

/** 館内で共有する素材（テクスチャはブラウザ内で生成） */
export function useLibraryMaterials(): LibraryMaterials {
  const materials = useMemo<LibraryMaterials>(() => {
    const woodTexture = createWoodTexture('#6e4a2c', 'wood');
    const darkWoodTexture = createWoodTexture('#3f2817', 'dark_wood');
    return {
      wood: new MeshStandardMaterial({ map: woodTexture, roughness: 0.62 }),
      darkWood: new MeshStandardMaterial({ map: darkWoodTexture, roughness: 0.75 }),
      floor: new MeshStandardMaterial({ map: createFloorTexture(), roughness: 0.55, metalness: 0.02 }),
      plaster: new MeshStandardMaterial({ map: createPlasterTexture(), roughness: 0.95 }),
      ceiling: new MeshStandardMaterial({ color: '#6b5a45', roughness: 1 }),
      door: new MeshStandardMaterial({ map: darkWoodTexture, roughness: 0.6 }),
      brass: new MeshStandardMaterial({ color: '#b08a4a', roughness: 0.35, metalness: 0.8 }),
      lampShade: new MeshStandardMaterial({ color: '#1f3d2c', roughness: 0.4, metalness: 0.3, side: 2 }),
      bulb: new MeshBasicMaterial({ color: ATMOSPHERE.lamp_color }),
      windowGlass: new MeshBasicMaterial({ color: '#1b2a3d' }),
      rug: new MeshStandardMaterial({ map: createRugTexture(), roughness: 1 }),
      contactShadow: new MeshBasicMaterial({
        map: createContactShadowTexture(),
        color: '#000000',
        transparent: true,
        opacity: ATMOSPHERE.contact_shadow_opacity,
        depthWrite: false,
      }),
    };
  }, []);

  useEffect(
    () => () => {
      for (const material of Object.values(materials)) {
        material.map?.dispose();
        material.dispose();
      }
    },
    [materials],
  );
  return materials;
}
