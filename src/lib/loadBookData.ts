import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { Book, Display, ReadingRecord } from '../types/book.ts';
import type { LibraryLayout } from '../types/layout.ts';

export const DATA_DIR = join(process.cwd(), 'data');

export const DATA_FILES = {
  books: 'books.json',
  records: 'reading_records.json',
  displays: 'displays.json',
  layout: 'library_layout.json',
} as const;

export interface BookDataSet {
  books: Book[];
  records: ReadingRecord[];
  displays: Display[];
  layout: LibraryLayout;
}

function readJson<T>(fileName: string): T {
  return JSON.parse(readFileSync(join(DATA_DIR, fileName), 'utf8')) as T;
}

/** data/ 配下の書籍データ一式をビルド時に読み込み */
export function loadBookDataSet(): BookDataSet {
  return {
    books: readJson<Book[]>(DATA_FILES.books),
    records: readJson<ReadingRecord[]>(DATA_FILES.records),
    displays: readJson<Display[]>(DATA_FILES.displays),
    layout: readJson<LibraryLayout>(DATA_FILES.layout),
  };
}
