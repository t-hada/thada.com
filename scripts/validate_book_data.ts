import { loadBookDataSet } from '../src/lib/loadBookData.ts';
import { validateBookData } from '../src/lib/validateBookData.ts';

const { books, records, displays, layout } = loadBookDataSet();
const errors = validateBookData(books, records, displays, layout);
if (errors.length > 0) {
  console.error(`書籍データに ${errors.length} 件の問題があります:`);
  for (const error of errors) console.error(`  - ${error}`);
  process.exit(1);
}
console.log(`書籍データ OK（${books.length} 冊）`);
