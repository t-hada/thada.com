import assert from 'node:assert/strict';
import { test } from 'node:test';
import { placeBooks } from '../src/library/layout/placement.ts';
import { joinLibraryBooks } from '../src/lib/bookData.ts';
import { loadBookDataSet } from '../src/lib/loadBookData.ts';
import type { Book, ReadingRecord, ReadingStatus } from '../src/types/book.ts';

const { layout } = loadBookDataSet();

/** 判型と読書状態の違う本を n 冊作る（蔵書データに依存せず配置を検査するため） */
function sampleLibrary(count: number): { books: Book[]; records: ReadingRecord[] } {
  const statuses: ReadingStatus[] = ['finished', 'finished', 'finished', 'unread', 'reading', 'abandoned'];
  const sizes_mm: [number, number][] = [
    [148, 105],
    [173, 105],
    [188, 128],
    [210, 148],
    [297, 210],
  ];
  const books: Book[] = [];
  const records: ReadingRecord[] = [];
  for (let index = 0; index < count; index += 1) {
    const id = `book_${String(index).padStart(3, '0')}`;
    const [height_mm, width_mm] = sizes_mm[index % sizes_mm.length] as [number, number];
    const status = statuses[index % statuses.length] as ReadingStatus;
    books.push({
      id,
      title: `本 ${index}`,
      subtitle: null,
      authors: ['著者'],
      publisher: null,
      isbn: null,
      published_at: null,
      description: '',
      categories: [],
      page_count: null,
      images: { cover: null, back_cover: null, spine: null },
      dimensions: { height_mm, width_mm, thickness_mm: 8 + (index % 7) * 4 },
      binding: index % 2 === 0 ? 'right' : 'left',
      color: null,
      links: [],
    });
    records.push({
      id: `record_${index}`,
      book_id: id,
      status,
      purchased_at: null,
      started_at: null,
      finished_at: status === 'finished' || status === 'abandoned' ? `2025-01-${String((index % 28) + 1).padStart(2, '0')}` : null,
      rating: null,
      favorite: index % 9 === 0,
      review: '',
      notes: [],
      quotes: [],
      tags: [],
    });
  }
  return { books, records };
}

function placementsById(books: Book[], records: ReadingRecord[]) {
  const placements = placeBooks(joinLibraryBooks(books, records, []), layout);
  return new Map(placements.map((placement) => [placement.book_id, placement]));
}

test('読了した本を1冊足しても既存の本は動かない', () => {
  const { books, records } = sampleLibrary(60);
  const before = placementsById(books, records);
  const added = sampleLibrary(1);
  const addedBook: Book = { ...(added.books[0] as Book), id: 'book_new' };
  const addedRecord: ReadingRecord = { ...(added.records[0] as ReadingRecord), book_id: 'book_new', favorite: false, finished_at: '2026-12-31' };
  const after = placementsById([...books, addedBook], [...records, addedRecord]);
  for (const [book_id, placement] of before) {
    const moved = after.get(book_id);
    assert.ok(moved, `${book_id} が消えた`);
    assert.ok(placement.position.distanceTo(moved.position) < 1e-9, `${book_id} が動いた`);
  }
  assert.equal(after.get('book_new')?.display_type, 'shelf');
});

test('全冊に重複しない位置が割り当てられ、床より上にある', () => {
  const { books, records } = sampleLibrary(60);
  const placements = [...placementsById(books, records).values()];
  assert.equal(placements.length, books.length);
  for (const placement of placements) {
    assert.ok(placement.position.y > 0, `${placement.book_id} が床に埋まっている`);
    for (const other of placements) {
      if (other === placement) continue;
      assert.ok(placement.position.distanceTo(other.position) > 0.005, `${placement.book_id} と ${other.book_id} が重なる`);
    }
  }
});

test('本が0冊でも配置できる', () => {
  assert.equal(placeBooks([], layout).length, 0);
});
