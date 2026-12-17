/** 製本の綴じ方向。縦書きの和書は右綴じ、横書きは左綴じ */
export type Binding = 'right' | 'left';

export type ReadingStatus = 'unread' | 'reading' | 'finished' | 'abandoned';

export type DisplayType = 'shelf' | 'face_up' | 'tsundoku' | 'overflow';

export interface BookLink {
  label: string;
  url: string;
}

export interface BookImages {
  cover: string | null;
  back_cover: string | null;
  spine: string | null;
}

export interface BookDimensions {
  height_mm: number;
  width_mm: number;
  thickness_mm: number;
}

/** 書籍そのものの情報（data/books.json） */
export interface Book {
  id: string;
  title: string;
  /** 副題（無ければ null）。背表紙には書名だけを出す */
  subtitle: string | null;
  authors: string[];
  publisher: string | null;
  isbn: string | null;
  published_at: string | null;
  description: string;
  categories: string[];
  page_count: number | null;
  images: BookImages;
  dimensions: BookDimensions;
  binding: Binding;
  /** 背表紙・表紙の地色（#rrggbb）。null なら ID から決める */
  color: string | null;
  links: BookLink[];
}

export interface PageNote {
  page: number | null;
  content: string;
}

/** 個人の読書記録（data/reading_records.json）。リポジトリ上のデータはすべて公開扱い */
export interface ReadingRecord {
  id: string;
  book_id: string;
  status: ReadingStatus;
  purchased_at: string | null;
  started_at: string | null;
  finished_at: string | null;
  rating: number | null;
  favorite: boolean;
  review: string;
  notes: PageNote[];
  quotes: PageNote[];
  tags: string[];
}

/** 展示設定の個別上書き（data/displays.json）。無い本は読書状態から既定値を決める */
export interface Display {
  id: string;
  book_id: string;
  display_type: DisplayType;
  display_priority: number;
  shelf_id: string | null;
}

/** 書籍・読書記録・展示設定を結合した、館内に並ぶ1冊 */
export interface LibraryBook {
  book: Book;
  record: ReadingRecord;
  display_type: DisplayType;
  display_priority: number;
  shelf_id: string | null;
}
