/**
 * ISBN から書誌情報を取得して data/books.json と data/reading_records.json に追記
 *
 * 使い方: npm run book:add -- <ISBN>... [--status unread|reading|finished|abandoned] [--binding right|left]
 *
 * 書名・著者・出版社・出版日・内容紹介は openBD、ページ数・判型（高さ）・分類は国立国会図書館サーチから取る。
 * 表紙画像は取得元ごとに再配信の可否が異なるため取得しない（images は手動で設定する）。
 */
import { writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { parseArgs } from 'node:util';
import { DATA_DIR, DATA_FILES, loadBookDataSet } from '../src/lib/loadBookData.ts';
import { validateBookData } from '../src/lib/validateBookData.ts';
import type { Binding, Book, BookDimensions, ReadingRecord, ReadingStatus } from '../src/types/book.ts';

const OPENBD_URL = 'https://api.openbd.jp/v1/get?isbn=';
const NDL_OPENSEARCH_URL = 'https://ndlsearch.ndl.go.jp/api/opensearch?isbn=';
const REQUEST_INTERVAL_MS = 500;
/** 1枚（2ページ）あたりの紙の厚みと表紙2枚ぶんの厚み。ページ数から厚みを見積もる */
const SHEET_THICKNESS_MM = 0.08;
const COVER_THICKNESS_MM = 2;
const DEFAULT_PAGE_COUNT = 250;

/** NDL の大きさ（cm、切り上げ）から判型の縦横を推定 */
const SIZE_BY_HEIGHT_CM: Record<number, [number, number]> = {
  15: [148, 105],
  16: [151, 105],
  17: [173, 105],
  18: [173, 105],
  19: [188, 128],
  20: [197, 135],
  21: [210, 148],
  22: [218, 152],
};
const DEFAULT_SIZE: [number, number] = [188, 128];

interface Metadata {
  title: string | null;
  authors: string[];
  publisher: string | null;
  published_at: string | null;
  description: string;
  categories: string[];
  page_count: number | null;
  height_cm: number | null;
  ndl_url: string | null;
}

/** ISBN-10/13 を検査して ISBN-13 に正規化。不正なら null */
export function normalizeIsbn(input: string): string | null {
  const digits = input.replace(/[-\s]/g, '').toUpperCase();
  if (/^\d{9}[\dX]$/.test(digits)) {
    const body = `978${digits.slice(0, 9)}`;
    return body + isbn13CheckDigit(body);
  }
  if (/^\d{13}$/.test(digits) && isbn13CheckDigit(digits.slice(0, 12)) === digits[12]) return digits;
  return null;
}

function isbn13CheckDigit(first12: string): string {
  const sum = [...first12].reduce((total, digit, index) => total + Number(digit) * (index % 2 === 0 ? 1 : 3), 0);
  return String((10 - (sum % 10)) % 10);
}

/** 「夏目, 漱石, 1867-1916」→「夏目漱石」 */
function formatPersonName(raw: string): string {
  const parts = raw.split(',').map((part) => part.trim()).filter((part) => part && !/^\d{3,4}-?(\d{3,4})?$/.test(part));
  const is_latin = parts.every((part) => /^[\x20-\x7e]+$/.test(part));
  // 和名は「前田 健太郎」のように姓名の間に空白が入って届くことがあるので詰める
  return is_latin ? [...parts].reverse().join(' ') : parts.join('').replace(/[\s\u3000]+/g, '');
}

/** 「書名 : 副題」の形で届く書名を書名と副題に分ける */
export function splitTitle(raw: string): { title: string; subtitle: string | null } {
  const [title, ...rest] = raw.split(/\s+[:：]\s+/);
  const subtitle = rest.join(' ').trim();
  return { title: (title ?? raw).trim(), subtitle: subtitle || null };
}

/** 「200403」「20040315」→「2004-03」「2004-03-15」 */
function formatPubdate(raw: string | undefined): string | null {
  const digits = raw?.replace(/\D/g, '') ?? '';
  if (digits.length >= 8) return `${digits.slice(0, 4)}-${digits.slice(4, 6)}-${digits.slice(6, 8)}`;
  if (digits.length >= 6) return `${digits.slice(0, 4)}-${digits.slice(4, 6)}`;
  if (digits.length >= 4) return digits.slice(0, 4);
  return null;
}

interface OpenBdRecord {
  summary?: { title?: string; author?: string; publisher?: string; pubdate?: string };
  onix?: {
    DescriptiveDetail?: { Contributor?: { PersonName?: { content?: string } }[] };
    CollateralDetail?: { TextContent?: { TextType?: string; Text?: string }[] };
  };
}

async function fetchOpenBd(isbn: string): Promise<Partial<Metadata>> {
  const response = await fetch(OPENBD_URL + isbn);
  if (!response.ok) throw new Error(`openBD HTTP ${response.status}`);
  const [record] = (await response.json()) as (OpenBdRecord | null)[];
  if (!record) return {};
  const contributors = record.onix?.DescriptiveDetail?.Contributor ?? [];
  const authors = contributors
    .map((contributor) => contributor.PersonName?.content)
    .filter((name): name is string => Boolean(name))
    .map(formatPersonName);
  const texts = record.onix?.CollateralDetail?.TextContent ?? [];
  const description = texts.find((text) => text.TextType === '03')?.Text ?? texts.find((text) => text.TextType === '02')?.Text ?? '';
  return {
    title: record.summary?.title || null,
    authors: authors.length > 0 ? authors : record.summary?.author ? [formatPersonName(record.summary.author)] : [],
    publisher: record.summary?.publisher || null,
    published_at: formatPubdate(record.summary?.pubdate),
    description,
  };
}

function xmlValues(xml: string, tag: string): string[] {
  const pattern = new RegExp(`<${tag}(?:\\s[^>]*)?>([^<]*)</${tag}>`, 'g');
  return [...xml.matchAll(pattern)].map((match) => (match[1] ?? '').trim());
}

async function fetchNdl(isbn: string): Promise<Partial<Metadata>> {
  const response = await fetch(NDL_OPENSEARCH_URL + isbn);
  if (!response.ok) throw new Error(`NDL HTTP ${response.status}`);
  const xml = await response.text();
  // 同じ ISBN に複数の書誌（版・電子化記録など）が返るため、項目ごとに値を持つ最初の書誌を使う
  const items = xml.split('<item>').slice(1).map((chunk) => chunk.split('</item>')[0] ?? '');
  const item = items[0];
  if (!item) return {};
  const extents = items.map((candidate) => xmlValues(candidate, 'dc:extent').join(' ')).find((text) => /\d/.test(text)) ?? '';
  const pages = extents.match(/(\d+)\s*p/);
  const height = extents.match(/(\d+)\s*cm/);
  const ndc = items
    .map((candidate) => candidate.match(/<dc:subject xsi:type="dcndl:NDC(?:9|10)">([^<]+)<\/dc:subject>/)?.[1])
    .find(Boolean);
  const subjects = [...new Set(items.flatMap((candidate) => [...candidate.matchAll(/<dc:subject>([^<]+)<\/dc:subject>/g)].map((match) => match[1] ?? '')))];
  return {
    title: xmlValues(item, 'dc:title')[0] ?? null,
    authors: xmlValues(item, 'dc:creator').map(formatPersonName),
    publisher: xmlValues(item, 'dc:publisher')[0] ?? null,
    published_at: formatPubdate(xmlValues(item, 'dcterms:issued')[0]),
    categories: [...(ndc ? [`NDC ${ndc}`] : []), ...subjects.filter(Boolean)],
    page_count: pages ? Number(pages[1]) : null,
    height_cm: height ? Number(height[1]) : null,
    ndl_url: xmlValues(item, 'link')[0] ?? null,
  };
}

/** openBD を優先し、欠けている項目を NDL で補う */
function mergeMetadata(openBd: Partial<Metadata>, ndl: Partial<Metadata>): Metadata {
  return {
    title: openBd.title ?? ndl.title ?? null,
    authors: openBd.authors?.length ? openBd.authors : (ndl.authors ?? []),
    // 「ＮＨＫ出版」のような全角英数を半角に揃える
    publisher: (openBd.publisher ?? ndl.publisher)?.normalize('NFKC') ?? null,
    published_at: openBd.published_at ?? ndl.published_at ?? null,
    description: openBd.description ?? '',
    categories: ndl.categories ?? [],
    page_count: ndl.page_count ?? null,
    height_cm: ndl.height_cm ?? null,
    ndl_url: ndl.ndl_url ?? null,
  };
}

/** 判型とページ数から寸法を見積もる（実物と違えば books.json を手で直す） */
export function estimateDimensions(height_cm: number | null, page_count: number | null): BookDimensions {
  const known = height_cm === null ? undefined : SIZE_BY_HEIGHT_CM[height_cm];
  const [height_mm, width_mm] =
    known ?? (height_cm !== null && height_cm > 22 ? [height_cm * 10, Math.round(height_cm * 7.1)] : DEFAULT_SIZE);
  const pages = page_count ?? DEFAULT_PAGE_COUNT;
  return { height_mm, width_mm, thickness_mm: Math.round((pages / 2) * SHEET_THICKNESS_MM + COVER_THICKNESS_MM) };
}

async function safely<T>(label: string, task: () => Promise<T>, fallback: T): Promise<T> {
  try {
    return await task();
  } catch (error) {
    console.warn(`  ${label} の取得に失敗: ${String(error)}`);
    return fallback;
  }
}

const sleep = (duration_ms: number) => new Promise((resolve) => setTimeout(resolve, duration_ms));

async function main(): Promise<void> {
  const { values, positionals } = parseArgs({
    allowPositionals: true,
    options: { status: { type: 'string', default: 'unread' }, binding: { type: 'string', default: 'right' } },
  });
  const status = values.status as ReadingStatus;
  const binding = values.binding as Binding;
  if (!['unread', 'reading', 'finished', 'abandoned'].includes(status)) throw new Error(`--status が不正: ${status}`);
  if (binding !== 'right' && binding !== 'left') throw new Error(`--binding が不正: ${binding}`);
  if (positionals.length === 0) throw new Error('ISBN を1つ以上指定してください');

  const data = loadBookDataSet();
  const books = [...data.books];
  const records = [...data.records];
  for (const input of positionals) {
    const isbn = normalizeIsbn(input);
    if (!isbn) {
      console.error(`× ${input}: ISBN として不正`);
      continue;
    }
    if (books.some((book) => book.isbn === isbn)) {
      console.log(`- ${isbn}: 登録済みのためスキップ`);
      continue;
    }
    const openBd = await safely('openBD', () => fetchOpenBd(isbn), {});
    const ndl = await safely('国立国会図書館サーチ', () => fetchNdl(isbn), {});
    const metadata = mergeMetadata(openBd, ndl);
    if (!metadata.title) {
      console.error(`× ${isbn}: 書誌情報が見つからない`);
      continue;
    }
    const id = `book_${isbn}`;
    const { title, subtitle } = splitTitle(metadata.title);
    const book: Book = {
      id,
      title,
      subtitle,
      authors: metadata.authors.length > 0 ? metadata.authors : ['著者不明'],
      publisher: metadata.publisher,
      isbn,
      published_at: metadata.published_at,
      description: metadata.description,
      categories: metadata.categories,
      page_count: metadata.page_count,
      images: { cover: null, back_cover: null, spine: null },
      dimensions: estimateDimensions(metadata.height_cm, metadata.page_count),
      binding,
      color: null,
      links: metadata.ndl_url ? [{ label: '国立国会図書館サーチ', url: metadata.ndl_url }] : [],
    };
    const record: ReadingRecord = {
      id: `record_${isbn}`,
      book_id: id,
      status,
      purchased_at: null,
      started_at: null,
      finished_at: null,
      rating: null,
      favorite: false,
      review: '',
      notes: [],
      quotes: [],
      tags: [],
    };
    books.push(book);
    records.push(record);
    const { height_mm, width_mm, thickness_mm } = book.dimensions;
    console.log(`+ ${isbn}: ${book.title} / ${book.authors.join('・')}（${height_mm}×${width_mm}×${thickness_mm}mm）`);
    await sleep(REQUEST_INTERVAL_MS);
  }

  const errors = validateBookData(books, records, data.displays, data.layout);
  if (errors.length > 0) throw new Error(`追記後のデータが不正:\n${errors.join('\n')}`);
  writeFileSync(join(DATA_DIR, DATA_FILES.books), `${JSON.stringify(books, null, 2)}\n`);
  writeFileSync(join(DATA_DIR, DATA_FILES.records), `${JSON.stringify(records, null, 2)}\n`);
  console.log(`books.json: ${books.length} 冊`);
}

if (import.meta.main) {
  main().catch((error: unknown) => {
    console.error(String(error instanceof Error ? error.message : error));
    process.exit(1);
  });
}
