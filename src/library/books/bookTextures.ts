import { CanvasTexture, SRGBColorSpace, type Texture } from 'three';
import { ratingStars, statusLabel } from '../../lib/bookData.ts';
import type { Book, LibraryBook } from '../../types/book.ts';
import { TEXTURE } from '../config.ts';
import { bookColor, inkColor } from './bookColor.ts';

const SERIF_FONT = '"Hiragino Mincho ProN", "Yu Mincho", "YuMincho", "Noto Serif JP", serif';
const SANS_FONT = '"Hiragino Sans", "Yu Gothic", "Noto Sans JP", sans-serif';

/** 縦書きで 90 度回転させる文字（長音・括弧・ダッシュ類と半角英数） */
const ROTATED_CHARACTERS = new Set([...'ー－—―‐…‥〜～-–=＝()（）「」『』【】〔〕［］[]〈〉《》<>＜＞:：;；']);
const SMALL_KANA = new Set([...'ぁぃぅぇぉっゃゅょゎァィゥェォッャュョヮヵヶ']);
const TRAILING_PUNCTUATION = new Set([...'、。，．']);

function createCanvas(width_mm: number, height_mm: number): { canvas: HTMLCanvasElement; context: CanvasRenderingContext2D; scale: number } {
  const scale = Math.min(TEXTURE.px_per_mm, TEXTURE.max_px / Math.max(width_mm, height_mm));
  const canvas = document.createElement('canvas');
  canvas.width = Math.max(8, Math.round(width_mm * scale));
  canvas.height = Math.max(8, Math.round(height_mm * scale));
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas が使えません');
  return { canvas, context, scale };
}

function toTexture(canvas: HTMLCanvasElement): Texture {
  const texture = new CanvasTexture(canvas);
  texture.colorSpace = SRGBColorSpace;
  texture.anisotropy = 4;
  return texture;
}

/**
 * 1文字ずつ縦に並べて描画
 *
 * 収まらなければ文字を縮め、最小サイズでも収まらなければ末尾を「…」で切る。
 *
 * Returns:
 *   描画に使った高さ（px）
 */
function drawVerticalText(
  context: CanvasRenderingContext2D,
  text: string,
  center_x_px: number,
  top_y_px: number,
  font_px: number,
  max_height_px: number,
  font_family: string,
): number {
  const characters = [...text];
  const pitch = 1.08;
  const min_font_px = font_px * 0.55;
  let size_px = Math.max(min_font_px, Math.min(font_px, max_height_px / (characters.length * pitch)));
  let visible = characters;
  const capacity = Math.floor(max_height_px / (size_px * pitch));
  if (characters.length > capacity) {
    visible = [...characters.slice(0, Math.max(1, capacity - 1)), '…'];
  }
  size_px = Math.max(1, size_px);
  context.font = `${size_px}px ${font_family}`;
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  visible.forEach((character, index) => {
    const y_px = top_y_px + (index + 0.5) * size_px * pitch;
    context.save();
    context.translate(center_x_px, y_px);
    if (ROTATED_CHARACTERS.has(character) || /[A-Za-z0-9]/.test(character)) {
      context.rotate(Math.PI / 2);
    } else if (SMALL_KANA.has(character)) {
      context.translate(size_px * 0.1, -size_px * 0.1);
    } else if (TRAILING_PUNCTUATION.has(character)) {
      context.translate(size_px * 0.3, -size_px * 0.3);
    }
    context.fillText(character, 0, 0);
    context.restore();
  });
  return visible.length * size_px * pitch;
}

/** 背表紙（タイトル・著者・出版社を縦書き） */
export function createSpineTexture(book: Book): Texture {
  const { thickness_mm, height_mm } = book.dimensions;
  const { canvas, context, scale } = createCanvas(thickness_mm, height_mm);
  const background = bookColor(book);
  const ink = inkColor(background);
  context.fillStyle = background;
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = ink;
  context.globalAlpha = 0.5;
  context.fillRect(0, canvas.height * 0.035, canvas.width, Math.max(1, scale * 0.6));
  context.fillRect(0, canvas.height * 0.94, canvas.width, Math.max(1, scale * 0.6));
  context.globalAlpha = 1;

  const center_x_px = canvas.width / 2;
  const title_font_px = Math.min(canvas.width * 0.62, 9 * scale);
  const title_top_px = canvas.height * 0.07;
  const title_space_px = canvas.height * 0.58;
  drawVerticalText(context, book.title, center_x_px, title_top_px, title_font_px, title_space_px, SERIF_FONT);
  const author_font_px = Math.min(canvas.width * 0.45, 5.5 * scale);
  drawVerticalText(context, book.authors.join('・'), center_x_px, canvas.height * 0.68, author_font_px, canvas.height * 0.2, SERIF_FONT);
  if (book.publisher) {
    context.font = `${Math.min(canvas.width * 0.32, 3.5 * scale)}px ${SANS_FONT}`;
    context.textAlign = 'center';
    context.fillText(book.publisher.slice(0, 6), center_x_px, canvas.height * 0.965, canvas.width * 0.9);
  }
  return toTexture(canvas);
}

/** 表表紙（画像が無いときの仮表紙） */
export function createCoverTexture(book: Book): Texture {
  const { width_mm, height_mm } = book.dimensions;
  const { canvas, context, scale } = createCanvas(width_mm, height_mm);
  const background = bookColor(book);
  const ink = inkColor(background);
  context.fillStyle = background;
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.strokeStyle = ink;
  context.globalAlpha = 0.45;
  context.lineWidth = Math.max(1, scale * 0.5);
  context.strokeRect(canvas.width * 0.06, canvas.height * 0.04, canvas.width * 0.88, canvas.height * 0.92);
  context.globalAlpha = 1;
  context.fillStyle = ink;
  if (book.binding === 'right') {
    drawVerticalText(context, book.title, canvas.width * 0.68, canvas.height * 0.1, 13 * scale, canvas.height * 0.62, SERIF_FONT);
    drawVerticalText(context, book.authors.join('・'), canvas.width * 0.32, canvas.height * 0.42, 6.5 * scale, canvas.height * 0.45, SERIF_FONT);
  } else {
    context.textAlign = 'center';
    context.textBaseline = 'middle';
    context.font = `${10 * scale}px ${SERIF_FONT}`;
    context.fillText(book.title, canvas.width / 2, canvas.height * 0.32, canvas.width * 0.8);
    context.font = `${6 * scale}px ${SERIF_FONT}`;
    context.fillText(book.authors.join(', '), canvas.width / 2, canvas.height * 0.72, canvas.width * 0.8);
  }
  return toTexture(canvas);
}

/** 裏表紙 */
export function createBackCoverTexture(book: Book): Texture {
  const { width_mm, height_mm } = book.dimensions;
  const { canvas, context, scale } = createCanvas(width_mm, height_mm);
  const background = bookColor(book);
  context.fillStyle = background;
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = inkColor(background);
  context.globalAlpha = 0.7;
  context.font = `${4 * scale}px ${SANS_FONT}`;
  context.textAlign = 'left';
  const lines = [book.publisher ?? '', book.isbn ? `ISBN ${book.isbn}` : ''].filter(Boolean);
  lines.forEach((line, index) => {
    context.fillText(line, canvas.width * 0.1, canvas.height * (0.86 + index * 0.05), canvas.width * 0.8);
  });
  return toTexture(canvas);
}

/** 天・地・小口の紙の断面 */
export function createPageEdgeTexture(): Texture {
  const canvas = document.createElement('canvas');
  canvas.width = 64;
  canvas.height = 64;
  const context = canvas.getContext('2d');
  if (!context) throw new Error('2D canvas が使えません');
  context.fillStyle = '#ece3cf';
  context.fillRect(0, 0, 64, 64);
  context.strokeStyle = '#cfc3a8';
  context.lineWidth = 1;
  for (let y_px = 1; y_px < 64; y_px += 3) {
    context.beginPath();
    context.moveTo(0, y_px);
    context.lineTo(64, y_px);
    context.stroke();
  }
  return toTexture(canvas);
}

/** 開いたときの最初のページ（書名・著者・読了日・評価） */
export function createTitlePageTexture(libraryBook: LibraryBook): Texture {
  const { book, record } = libraryBook;
  const { width_mm, height_mm } = book.dimensions;
  const { canvas, context, scale } = createCanvas(width_mm, height_mm);
  context.fillStyle = '#f4eddc';
  context.fillRect(0, 0, canvas.width, canvas.height);
  context.fillStyle = '#2a2420';
  context.textAlign = 'center';
  context.textBaseline = 'middle';
  const max_width_px = canvas.width * 0.84;
  context.font = `${8 * scale}px ${SERIF_FONT}`;
  context.fillText(book.title, canvas.width / 2, canvas.height * 0.24, max_width_px);
  context.font = `${5 * scale}px ${SERIF_FONT}`;
  context.fillText(book.authors.join('・'), canvas.width / 2, canvas.height * 0.34, max_width_px);
  context.font = `${4.2 * scale}px ${SANS_FONT}`;
  const details = [
    statusLabel(record.status),
    record.finished_at ? `読了 ${record.finished_at}` : '',
    ratingStars(record.rating),
  ].filter(Boolean);
  details.forEach((line, index) => {
    context.fillText(line, canvas.width / 2, canvas.height * (0.56 + index * 0.07), max_width_px);
  });
  return toTexture(canvas);
}
