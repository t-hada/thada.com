import type { Book, Display, ReadingRecord } from '../types/book.ts';
import type { LibraryLayout } from '../types/layout.ts';

const STATUSES = new Set(['unread', 'reading', 'finished', 'abandoned']);
const DISPLAY_TYPES = new Set(['shelf', 'face_up', 'tsundoku', 'overflow']);
const DATE_PATTERN = /^\d{4}-\d{2}-\d{2}$/;
const COLOR_PATTERN = /^#[0-9a-fA-F]{6}$/;

/**
 * 書籍データ一式の整合性を検査
 *
 * Returns:
 *   違反メッセージの一覧（空なら正常）
 */
export function validateBookData(
  books: Book[],
  records: ReadingRecord[],
  displays: Display[],
  layout: LibraryLayout,
): string[] {
  const errors: string[] = [];
  const bookIds = new Set<string>();
  for (const book of books) {
    if (bookIds.has(book.id)) errors.push(`書籍 ID が重複: ${book.id}`);
    bookIds.add(book.id);
    if (!book.title) errors.push(`${book.id}: title が空`);
    if (book.authors.length === 0) errors.push(`${book.id}: authors が空`);
    const { height_mm, width_mm, thickness_mm } = book.dimensions;
    if (!(height_mm > 0 && width_mm > 0 && thickness_mm > 0)) errors.push(`${book.id}: dimensions は正の値`);
    if (book.binding !== 'right' && book.binding !== 'left') errors.push(`${book.id}: binding は right / left`);
    if (book.color !== null && !COLOR_PATTERN.test(book.color)) errors.push(`${book.id}: color は #rrggbb`);
    if (book.published_at !== null && !/^\d{4}(-\d{2}(-\d{2})?)?$/.test(book.published_at)) {
      errors.push(`${book.id}: published_at は YYYY / YYYY-MM / YYYY-MM-DD`);
    }
  }

  const recordedBookIds = new Set<string>();
  for (const record of records) {
    if (!bookIds.has(record.book_id)) errors.push(`${record.id}: 存在しない書籍 ${record.book_id}`);
    if (recordedBookIds.has(record.book_id)) errors.push(`${record.book_id}: 読書記録が複数ある`);
    recordedBookIds.add(record.book_id);
    if (!STATUSES.has(record.status)) errors.push(`${record.id}: status が不正 (${record.status})`);
    if (record.rating !== null && !(Number.isInteger(record.rating) && record.rating >= 1 && record.rating <= 5)) {
      errors.push(`${record.id}: rating は 1〜5 の整数か null`);
    }
    for (const key of ['purchased_at', 'started_at', 'finished_at'] as const) {
      const value = record[key];
      if (value !== null && !DATE_PATTERN.test(value)) errors.push(`${record.id}: ${key} は YYYY-MM-DD`);
    }
  }
  for (const bookId of bookIds) {
    if (!recordedBookIds.has(bookId)) errors.push(`${bookId}: 読書記録が無い`);
  }

  const shelfIds = new Set(layout.shelves.map((shelf) => shelf.id));
  const displayedBookIds = new Set<string>();
  for (const display of displays) {
    if (!bookIds.has(display.book_id)) errors.push(`${display.id}: 存在しない書籍 ${display.book_id}`);
    if (displayedBookIds.has(display.book_id)) errors.push(`${display.book_id}: 展示設定が複数ある`);
    displayedBookIds.add(display.book_id);
    if (!DISPLAY_TYPES.has(display.display_type)) errors.push(`${display.id}: display_type が不正`);
    if (display.shelf_id !== null && !shelfIds.has(display.shelf_id)) {
      errors.push(`${display.id}: 存在しない棚 ${display.shelf_id}`);
    }
  }
  return errors;
}
