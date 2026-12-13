/** 日英の文字列。Home の自己紹介・経歴・連絡先だけが日英対応 */
export interface Bilingual {
  ja: string;
  en: string;
}

export type CareerKind = 'work' | 'education' | 'activity';

export interface CareerHighlight {
  title: Bilingual;
  body: Bilingual;
  url: string | null;
}

/** 経歴タイムラインの1項目（data/career.json）。ファイルの並び順がそのまま表示順 */
export interface CareerEntry {
  id: string;
  kind: CareerKind;
  period: Bilingual;
  organization: Bilingual;
  /** 見出しのリンク先（卒論・外部サイトなど） */
  url: string | null;
  role: Bilingual | null;
  summary: Bilingual;
  highlights: CareerHighlight[];
  tags: string[];
}

export interface ProfileLink {
  label: string;
  url: string;
}

/** 自己紹介と連絡先（data/profile.json） */
export interface Profile {
  name: Bilingual;
  role: Bilingual;
  intro: { ja: string[]; en: string[] };
  contact: { email: string; lead: Bilingual };
  links: ProfileLink[];
}
