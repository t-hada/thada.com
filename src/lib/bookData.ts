import type { Book, Display, DisplayType, ReadingRecord, LibraryBook } from '../types/book.ts';

/**
 * 展示方法の既定値
 *
 * displays.json に上書きが無い本はここで決める。未読・読書中は積ん読、
 * 読み終えた本のうち favorite は平積み、それ以外は本棚。
 */
export function defaultDisplayType(record: ReadingRecord): DisplayType {
  if (record.status === 'unread' || record.status === 'reading') return 'tsundoku';
  return record.favorite ? 'face_up' : 'shelf';
}

/**
 * 書籍・読書記録・展示設定を結合
 *
 * Args:
 *   books: 書籍情報
 *   records: 読書記録（1冊につき1件）
 *   displays: 展示設定の上書き
 *
 * Returns:
 *   陳列順（優先度の降順、読了日の昇順、ID 順）に並べた館内の本。
 *   読了日の昇順なので、新しく読んだ本は末尾に足され既存の本の位置は動かない
 *
 * Raises:
 *   Error: 読書記録の無い書籍がある場合
 */
export function joinLibraryBooks(books: Book[], records: ReadingRecord[], displays: Display[]): LibraryBook[] {
  const recordByBookId = new Map(records.map((record) => [record.book_id, record]));
  const displayByBookId = new Map(displays.map((display) => [display.book_id, display]));
  const libraryBooks = books.map((book): LibraryBook => {
    const record = recordByBookId.get(book.id);
    if (!record) throw new Error(`読書記録がありません: ${book.id}`);
    const display = displayByBookId.get(book.id);
    return {
      book,
      record,
      display_type: display?.display_type ?? defaultDisplayType(record),
      display_priority: display?.display_priority ?? 0,
      shelf_id: display?.shelf_id ?? null,
    };
  });
  return libraryBooks.sort(compareDisplayOrder);
}

function compareDisplayOrder(a: LibraryBook, b: LibraryBook): number {
  if (a.display_priority !== b.display_priority) return b.display_priority - a.display_priority;
  const finishedA = a.record.finished_at ?? '9999';
  const finishedB = b.record.finished_at ?? '9999';
  if (finishedA !== finishedB) return finishedA < finishedB ? -1 : 1;
  return a.book.id < b.book.id ? -1 : a.book.id > b.book.id ? 1 : 0;
}

const STATUS_LABEL: Record<ReadingRecord['status'], string> = {
  unread: '積ん読',
  reading: '読書中',
  finished: '読了',
  abandoned: '中断',
};

export function statusLabel(status: ReadingRecord['status']): string {
  return STATUS_LABEL[status];
}

export function ratingStars(rating: number | null): string {
  if (rating === null) return '';
  return '★'.repeat(rating) + '☆'.repeat(Math.max(0, 5 - rating));
}
