import { type CollectionEntry, getCollection } from 'astro:content';

export type Note = CollectionEntry<'notes'>;

const EXCERPT_LENGTH = 90;

/** 日付の新しい順に並べたノート */
export async function getSortedNotes(): Promise<Note[]> {
  const notes = await getCollection('notes');
  return notes.sort((a, b) => b.data.date.getTime() - a.data.date.getTime());
}

/** 本文の先頭を Markdown 記法を除いて切り出す */
export function noteExcerpt(note: Note, length = EXCERPT_LENGTH): string {
  const text = (note.body ?? '')
    .replace(/<[^>]+>/g, '')
    .replace(/^#+\s.*$/gm, '')
    .replace(/[*_`>#[\]]/g, '')
    .replace(/\s+/g, ' ')
    .trim();
  return text.length > length ? `${text.slice(0, length)}…` : text;
}

/** 一覧に出す見出し。タイトルの無い短文ノートは本文の冒頭を使う */
export function noteHeading(note: Note): string {
  return note.data.title ?? noteExcerpt(note, 40);
}

/** YYYY.MM.DD 形式 */
export function formatDate(date: Date): string {
  const year = date.getFullYear();
  const month = String(date.getMonth() + 1).padStart(2, '0');
  const day = String(date.getDate()).padStart(2, '0');
  return `${year}.${month}.${day}`;
}
