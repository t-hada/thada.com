import assert from 'node:assert/strict';
import { test } from 'node:test';
import { placeBooks } from '../src/library/layout/placement.ts';
import { joinLibraryBooks } from '../src/lib/bookData.ts';
import { loadBookDataSet } from '../src/lib/loadBookData.ts';
import type { Book, ReadingRecord } from '../src/types/book.ts';

const data = loadBookDataSet();

function placementsById(books: Book[], records: ReadingRecord[]) {
  const placements = placeBooks(joinLibraryBooks(books, records, data.displays), data.layout);
  return new Map(placements.map((placement) => [placement.book_id, placement]));
}

test('読了した本を1冊足しても既存の本は動かない', () => {
  const before = placementsById(data.books, data.records);
  const template = data.books[0] as Book;
  const added: Book = { ...template, id: 'book_new', title: '追加した本' };
  const addedRecord: ReadingRecord = {
    ...(data.records[0] as ReadingRecord),
    id: 'record_new',
    book_id: 'book_new',
    favorite: false,
    finished_at: '2026-12-31',
  };
  const after = placementsById([...data.books, added], [...data.records, addedRecord]);
  for (const [book_id, placement] of before) {
    const moved = after.get(book_id);
    assert.ok(moved, `${book_id} が消えた`);
    assert.ok(placement.position.distanceTo(moved.position) < 1e-9, `${book_id} が動いた`);
  }
  assert.equal(after.get('book_new')?.display_type, 'shelf');
});

test('全冊に重複しない位置が割り当てられ、本棚の本は床より上にある', () => {
  const placements = [...placementsById(data.books, data.records).values()];
  assert.equal(placements.length, data.books.length);
  for (const placement of placements) {
    assert.ok(placement.position.y > 0, `${placement.book_id} が床に埋まっている`);
    for (const other of placements) {
      if (other === placement) continue;
      assert.ok(placement.position.distanceTo(other.position) > 0.005, `${placement.book_id} と ${other.book_id} が重なる`);
    }
  }
});
