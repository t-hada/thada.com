import { useThree } from '@react-three/fiber';
import { useEffect } from 'react';
import type { PerspectiveCamera } from 'three';
import { VIEW } from '../config.ts';

/**
 * 画面の縦横比に合わせて縦の視野角を広げる
 *
 * 縦長のスマホでは縦の視野角を固定すると横がとても狭くなるため、横の視野角が最低値を下回らないようにする。
 */
export function ResponsiveFov() {
  const camera = useThree((state) => state.camera) as PerspectiveCamera;
  const aspect = useThree((state) => state.size.width / Math.max(1, state.size.height));
  useEffect(() => {
    const min_horizontal_rad = (VIEW.min_horizontal_fov_deg * Math.PI) / 180;
    const needed_vertical_deg = (2 * Math.atan(Math.tan(min_horizontal_rad / 2) / aspect) * 180) / Math.PI;
    camera.fov = Math.min(VIEW.max_vertical_fov_deg, Math.max(VIEW.vertical_fov_deg, needed_vertical_deg));
    camera.updateProjectionMatrix();
  }, [aspect, camera]);
  return null;
}
