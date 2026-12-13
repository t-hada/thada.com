import { CanvasTexture, RepeatWrapping, SRGBColorSpace, type Texture } from 'three';
import { stableRandom } from '../layout/stableRandom.ts';

/**
 * 館内の材質のテクスチャをブラウザ内で描く
 *
 * 画像ファイルを読み込まないので転送量が増えない。乱数は固定シードで、毎回同じ模様になる。
 */

type Draw = (context: CanvasRenderingContext2D, size_px: number) => void;

function canvasTexture(size_px: number, draw: Draw, repeat: boolean): Texture {
  const canvas = document.createElement('canvas');
  canvas.width = size_px;
  canvas.height = size_px;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas が使えません');
  draw(context, size_px);
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 8;
  if (repeat) {
    texture.wrapS = RepeatWrapping;
    texture.wrapT = RepeatWrapping;
  }
  return texture;
}

/**
 * 0〜1 の固定乱数列（mulberry32）
 *
 * stableRandom に連番を渡すだけだと隣り合う値が相関し、模様が斜めに並ぶため、
 * シードだけ stableRandom から取り、列は専用の生成器で作る。
 */
function sequence(seed: string): () => number {
  let state = Math.floor(stableRandom(seed, 'seed') * 0x100000000) >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 0x100000000;
  };
}

/** 木目（横方向に流れる年輪） */
export function createWoodTexture(base: string, seed: string): Texture {
  return canvasTexture(
    512,
    (context, size_px) => {
      const random = sequence(seed);
      context.fillStyle = base;
      context.fillRect(0, 0, size_px, size_px);
      for (let line = 0; line < 260; line += 1) {
        const y_px = random() * size_px;
        const amplitude_px = 0.5 + random() * 2.5;
        const frequency = 1 + random() * 2;
        const phase = random() * Math.PI * 2;
        context.strokeStyle = random() < 0.5 ? 'rgba(20, 10, 4, 0.12)' : 'rgba(255, 220, 170, 0.05)';
        context.lineWidth = 0.5 + random() * 1.4;
        context.beginPath();
        for (let x_px = 0; x_px <= size_px; x_px += 8) {
          const wave_px = Math.sin((x_px / size_px) * Math.PI * 2 * frequency + phase) * amplitude_px;
          if (x_px === 0) context.moveTo(x_px, y_px + wave_px);
          else context.lineTo(x_px, y_px + wave_px);
        }
        context.stroke();
      }
    },
    true,
  );
}

/** 床板（幅と色が少しずつ違う板を並べる） */
export function createFloorTexture(): Texture {
  return canvasTexture(
    1024,
    (context, size_px) => {
      const random = sequence('floor');
      const plank_count = 8;
      const plank_px = size_px / plank_count;
      for (let plank = 0; plank < plank_count; plank += 1) {
        let x_px = -random() * size_px * 0.5;
        while (x_px < size_px) {
          const length_px = size_px * (0.35 + random() * 0.4);
          const tone = 52 + Math.round(random() * 22);
          context.fillStyle = `rgb(${tone + 34}, ${tone + 14}, ${tone - 6})`;
          context.fillRect(x_px, plank * plank_px, length_px, plank_px);
          for (let line = 0; line < 10; line += 1) {
            context.strokeStyle = 'rgba(20, 10, 4, 0.18)';
            context.lineWidth = 1;
            const y_px = plank * plank_px + random() * plank_px;
            context.beginPath();
            context.moveTo(x_px, y_px);
            context.bezierCurveTo(x_px + length_px * 0.3, y_px + 4, x_px + length_px * 0.7, y_px - 4, x_px + length_px, y_px);
            context.stroke();
          }
          context.fillStyle = 'rgba(10, 5, 2, 0.75)';
          context.fillRect(x_px, plank * plank_px, 2, plank_px);
          x_px += length_px;
        }
        context.fillStyle = 'rgba(10, 5, 2, 0.8)';
        context.fillRect(0, plank * plank_px, size_px, 2);
      }
    },
    true,
  );
}

/** 漆喰の壁。床際と天井際を暗くして、隅に溜まる影を焼き込む */
export function createPlasterTexture(): Texture {
  return canvasTexture(
    512,
    (context, size_px) => {
      const random = sequence('plaster');
      context.fillStyle = '#cdbd9f';
      context.fillRect(0, 0, size_px, size_px);
      for (let spot = 0; spot < 900; spot += 1) {
        const radius_px = 4 + random() * 22;
        context.fillStyle = random() < 0.5 ? 'rgba(90, 70, 45, 0.05)' : 'rgba(255, 245, 225, 0.05)';
        context.beginPath();
        context.arc(random() * size_px, random() * size_px, radius_px, 0, Math.PI * 2);
        context.fill();
      }
      const shade = context.createLinearGradient(0, 0, 0, size_px);
      shade.addColorStop(0, 'rgba(20, 12, 6, 0.55)');
      shade.addColorStop(0.12, 'rgba(20, 12, 6, 0)');
      shade.addColorStop(0.82, 'rgba(20, 12, 6, 0)');
      shade.addColorStop(1, 'rgba(20, 12, 6, 0.65)');
      context.fillStyle = shade;
      context.fillRect(0, 0, size_px, size_px);
    },
    true,
  );
}

/** 家具の足元に落ちる柔らかい影 */
export function createContactShadowTexture(): Texture {
  return canvasTexture(
    128,
    (context, size_px) => {
      const gradient = context.createRadialGradient(size_px / 2, size_px / 2, size_px * 0.18, size_px / 2, size_px / 2, size_px / 2);
      gradient.addColorStop(0, 'rgba(0, 0, 0, 1)');
      gradient.addColorStop(1, 'rgba(0, 0, 0, 0)');
      context.fillStyle = gradient;
      context.fillRect(0, 0, size_px, size_px);
    },
    false,
  );
}

/** 閲覧机の下の絨毯（縁取りのある臙脂） */
export function createRugTexture(): Texture {
  return canvasTexture(
    512,
    (context, size_px) => {
      const random = sequence('rug');
      context.fillStyle = '#5a1f1c';
      context.fillRect(0, 0, size_px, size_px);
      context.strokeStyle = '#b08a4a';
      context.lineWidth = 10;
      context.strokeRect(28, 28, size_px - 56, size_px - 56);
      context.lineWidth = 3;
      context.strokeRect(52, 52, size_px - 104, size_px - 104);
      for (let fiber = 0; fiber < 4000; fiber += 1) {
        context.fillStyle = random() < 0.5 ? 'rgba(0, 0, 0, 0.08)' : 'rgba(255, 200, 160, 0.05)';
        context.fillRect(random() * size_px, random() * size_px, 2, 2);
      }
    },
    false,
  );
}
