import { ratingStars, statusLabel } from '../../lib/bookData.ts';
import type { LibraryBook } from '../../types/book.ts';

/** 開いた本の内容（書籍情報・感想・メモ・引用・リンク）を読みやすく表示 */
export function BookPanel({ libraryBook }: { libraryBook: LibraryBook }) {
  const { book, record } = libraryBook;
  return (
    <aside className="library-panel" aria-label={`${book.title} の読書記録`}>
      <h2>{book.title}</h2>
      {book.subtitle && <p className="library-panel-subtitle">{book.subtitle}</p>}
      <p className="library-panel-authors">{book.authors.join('・')}</p>
      <dl className="library-panel-meta">
        <dt>状態</dt>
        <dd>{statusLabel(record.status)}</dd>
        {record.finished_at && (
          <>
            <dt>読了日</dt>
            <dd>{record.finished_at}</dd>
          </>
        )}
        {record.rating !== null && (
          <>
            <dt>評価</dt>
            <dd>{ratingStars(record.rating)}</dd>
          </>
        )}
        {book.publisher && (
          <>
            <dt>出版社</dt>
            <dd>{book.publisher}</dd>
          </>
        )}
      </dl>
      {record.review && (
        <section>
          <h3>感想</h3>
          <p>{record.review}</p>
        </section>
      )}
      {record.notes.length > 0 && (
        <section>
          <h3>メモ</h3>
          <ul>
            {record.notes.map((note, index) => (
              <li key={index}>
                {note.page !== null && <span className="library-panel-page">p.{note.page}</span>}
                {note.content}
              </li>
            ))}
          </ul>
        </section>
      )}
      {record.quotes.length > 0 && (
        <section>
          <h3>印象に残った文章</h3>
          {record.quotes.map((quote, index) => (
            <blockquote key={index}>
              {quote.content}
              {quote.page !== null && <span className="library-panel-page">p.{quote.page}</span>}
            </blockquote>
          ))}
        </section>
      )}
      {book.links.length > 0 && (
        <section>
          <h3>リンク</h3>
          <ul>
            {book.links.map((link) => (
              <li key={link.url}>
                <a href={link.url} target="_blank" rel="noopener noreferrer">
                  {link.label}
                </a>
              </li>
            ))}
          </ul>
        </section>
      )}
      <p>
        <a href={`/library/books/${book.id}/`}>この本のページを開く</a>
      </p>
    </aside>
  );
}
