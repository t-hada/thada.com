import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import type { CareerEntry, Profile } from '../types/profile.ts';
import { DATA_DIR } from './loadBookData.ts';

/** data/profile.json と data/career.json をビルド時に読み込み */
export function loadProfile(): { profile: Profile; career: CareerEntry[] } {
  const read = (fileName: string): unknown => JSON.parse(readFileSync(join(DATA_DIR, fileName), 'utf8'));
  return { profile: read('profile.json') as Profile, career: read('career.json') as CareerEntry[] };
}
