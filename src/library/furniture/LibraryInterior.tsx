import type { LibraryLayout } from '../../types/layout.ts';
import { Lighting } from './Lighting.tsx';
import { useLibraryMaterials } from './materials.ts';
import { ReadingTable } from './ReadingArea.tsx';
import { Room } from './Room.tsx';
import { Shelf, Table } from './Shelving.tsx';

/** 図書館の建物・什器・照明（本以外の全部） */
export function LibraryInterior({ layout }: { layout: LibraryLayout }) {
  const materials = useLibraryMaterials();
  return (
    <>
      <Lighting layout={layout} materials={materials} />
      <Room layout={layout} materials={materials} />
      {layout.shelves.map((shelf) => (
        <Shelf key={shelf.id} shelf={shelf} materials={materials} />
      ))}
      {layout.tables.map((table) => (
        <Table key={table.id} table={table} materials={materials} />
      ))}
      {layout.reading_tables.map((table) => (
        <ReadingTable key={table.id} table={table} materials={materials} />
      ))}
    </>
  );
}
