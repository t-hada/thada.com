import type { Book } from '../../types/book.ts';
import { stableRandom } from '../layout/stableRandom.ts';

/** 古本らしい地色の候補 */
const BOOK_PALETTE = [
  '#7a2e2a', '#2f4858', '#5b6b3a', '#c9b48a', '#3d3a4b', '#8a5a2b', '#1f3a33',
  '#b9a27c', '#6a2f45', '#44546a', '#d8cfbd', '#4b3b2a', '#7d7461', '#2c2c34',
];

/** 本の地色。books.json の color が無ければ ID から決める（3D とサイトの両方で同じ色になる） */
export function bookColor(book: Book): string {
  if (book.color) return book.color;
  return BOOK_PALETTE[Math.floor(stableRandom(book.id, 'color') * BOOK_PALETTE.length)] as string;
}

/** 地色に対して読める文字色 */
export function inkColor(background: string): string {
  const value = Number.parseInt(background.slice(1), 16);
  const luminance = 0.299 * ((value >> 16) & 255) + 0.587 * ((value >> 8) & 255) + 0.114 * (value & 255);
  return luminance > 150 ? '#2a2420' : '#f1e8d6';
}
