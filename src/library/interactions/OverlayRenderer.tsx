import { useFrame } from '@react-three/fiber';
import { HELD_BOOK } from '../config.ts';

/**
 * 館内を描いたあと奥行きを消し、手元の本のレイヤーだけを重ねて描く
 *
 * 棚の近くで本を持っても棚板にめり込んで隠れないようにするため。
 */
export function OverlayRenderer() {
  useFrame(({ gl, scene, camera }) => {
    gl.autoClear = true;
    camera.layers.set(0);
    gl.render(scene, camera);
    gl.autoClear = false;
    gl.clearDepth();
    // 背景色があると2回目の描画でも画面全体が塗り直されるため外す
    const background = scene.background;
    scene.background = null;
    camera.layers.set(HELD_BOOK.overlay_layer);
    gl.render(scene, camera);
    camera.layers.set(0);
    scene.background = background;
  }, 1);
  return null;
}
