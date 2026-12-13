import { useEffect, useMemo, useRef } from 'react';
import {
  BoxGeometry,
  type Group,
  type Material,
  MeshStandardMaterial,
  SRGBColorSpace,
  type Texture,
  TextureLoader,
} from 'three';
import type { LibraryBook } from '../../types/book.ts';
import type { BookPlacement } from '../layout/placement.ts';
import { bookSize, frontCoverSign } from './bookFrame.ts';
import { bookColor } from './bookColor.ts';
import { createBackCoverTexture, createCoverTexture, createSpineTexture, createTitlePageTexture } from './bookTextures.ts';

const BOARD_THICKNESS_M = 0.0015;
const PAGE_INSET_M = 0.002;

/** 3D 上の本1冊を操作するためのハンドル */
export interface BookHandles {
  group: Group;
  /** 表表紙の綴じ側の軸。y 回転で表紙が開く */
  hinge: Group;
  /** 開いたときの最初のページを用意 */
  prepareTitlePage: () => void;
}

interface BookMeshProps {
  libraryBook: LibraryBook;
  placement: BookPlacement;
  pageEdgeTexture: Texture;
  onReady: (book_id: string, handles: BookHandles | null) => void;
}

/** BoxGeometry の面の並び（+x, -x, +y, -y, +z, -z）に合わせて素材を並べる */
function faceMaterials(plus_x: Material, minus_x: Material, edge: Material, spine_side: Material): Material[] {
  return [plus_x, minus_x, edge, edge, spine_side, edge];
}

export function BookMesh({ libraryBook, placement, pageEdgeTexture, onReady }: BookMeshProps) {
  const { book } = libraryBook;
  const groupRef = useRef<Group>(null);
  const hingeRef = useRef<Group>(null);
  const size = bookSize(book.dimensions);
  const cover_sign = frontCoverSign(book.binding);

  const resources = useMemo(() => {
    const color = bookColor(book);
    const coverTexture = createCoverTexture(book);
    const coverMaterial = new MeshStandardMaterial({ map: coverTexture, roughness: 0.75 });
    const backMaterial = new MeshStandardMaterial({ map: createBackCoverTexture(book), roughness: 0.75 });
    const spineMaterial = new MeshStandardMaterial({ map: createSpineTexture(book), roughness: 0.7 });
    const boardMaterial = new MeshStandardMaterial({ color, roughness: 0.8 });
    const paperMaterial = new MeshStandardMaterial({ color: '#efe6d2', roughness: 0.95 });
    const edgeMaterial = new MeshStandardMaterial({ map: pageEdgeTexture, roughness: 0.95 });
    const titlePageMaterial = new MeshStandardMaterial({ color: '#efe6d2', roughness: 0.95 });
    const outer_is_plus_x = cover_sign > 0;
    const coverFaces = outer_is_plus_x
      ? faceMaterials(coverMaterial, paperMaterial, boardMaterial, boardMaterial)
      : faceMaterials(paperMaterial, coverMaterial, boardMaterial, boardMaterial);
    const backFaces = outer_is_plus_x
      ? faceMaterials(paperMaterial, backMaterial, boardMaterial, boardMaterial)
      : faceMaterials(backMaterial, paperMaterial, boardMaterial, boardMaterial);
    const blockFaces = outer_is_plus_x
      ? faceMaterials(titlePageMaterial, paperMaterial, edgeMaterial, edgeMaterial)
      : faceMaterials(paperMaterial, titlePageMaterial, edgeMaterial, edgeMaterial);
    const spineFaces = faceMaterials(boardMaterial, boardMaterial, boardMaterial, spineMaterial);
    const coverGeometry = new BoxGeometry(BOARD_THICKNESS_M, size.height_m, size.width_m);
    const spineGeometry = new BoxGeometry(size.thickness_m, size.height_m, BOARD_THICKNESS_M);
    const block_width_m = size.width_m - BOARD_THICKNESS_M - PAGE_INSET_M;
    const blockGeometry = new BoxGeometry(
      Math.max(0.001, size.thickness_m - 2 * BOARD_THICKNESS_M),
      size.height_m - 2 * PAGE_INSET_M,
      block_width_m,
    );
    return {
      coverTexture,
      coverMaterial,
      titlePageMaterial,
      coverFaces,
      backFaces,
      blockFaces,
      spineFaces,
      coverGeometry,
      spineGeometry,
      blockGeometry,
      block_center_z_m: (PAGE_INSET_M - BOARD_THICKNESS_M) / 2,
      materials: [coverMaterial, backMaterial, spineMaterial, boardMaterial, paperMaterial, edgeMaterial, titlePageMaterial],
    };
  }, [book, cover_sign, pageEdgeTexture, size.height_m, size.thickness_m, size.width_m]);

  useEffect(() => {
    if (!book.images.cover) return;
    let disposed = false;
    new TextureLoader().load(book.images.cover, (texture) => {
      if (disposed) {
        texture.dispose();
        return;
      }
      texture.colorSpace = SRGBColorSpace;
      resources.coverMaterial.map = texture;
      resources.coverMaterial.needsUpdate = true;
    });
    return () => {
      disposed = true;
    };
  }, [book.images.cover, resources]);

  useEffect(() => {
    const group = groupRef.current;
    const hinge = hingeRef.current;
    if (!group || !hinge) return;
    group.position.copy(placement.position);
    group.quaternion.copy(placement.quaternion);
    let titlePageReady = false;
    onReady(book.id, {
      group,
      hinge,
      prepareTitlePage: () => {
        if (titlePageReady) return;
        titlePageReady = true;
        resources.titlePageMaterial.map = createTitlePageTexture(libraryBook);
        resources.titlePageMaterial.color.set('#ffffff');
        resources.titlePageMaterial.needsUpdate = true;
      },
    });
    return () => onReady(book.id, null);
  }, [book.id, onReady, placement, resources, libraryBook]);

  useEffect(
    () => () => {
      for (const material of resources.materials) {
        (material as MeshStandardMaterial).map?.dispose();
        material.dispose();
      }
      resources.coverGeometry.dispose();
      resources.spineGeometry.dispose();
      resources.blockGeometry.dispose();
    },
    [resources],
  );

  const board_offset_m = size.thickness_m / 2 - BOARD_THICKNESS_M / 2;
  return (
    <group ref={groupRef} userData={{ book_id: book.id }}>
      <mesh
        geometry={resources.blockGeometry}
        material={resources.blockFaces}
        position={[0, 0, resources.block_center_z_m]}
        userData={{ book_id: book.id }}
      />
      <mesh
        geometry={resources.spineGeometry}
        material={resources.spineFaces}
        position={[0, 0, size.width_m / 2 - BOARD_THICKNESS_M / 2]}
        userData={{ book_id: book.id }}
      />
      <mesh
        geometry={resources.coverGeometry}
        material={resources.backFaces}
        position={[-cover_sign * board_offset_m, 0, 0]}
        userData={{ book_id: book.id }}
      />
      <group ref={hingeRef} position={[cover_sign * board_offset_m, 0, size.width_m / 2]}>
        <mesh
          geometry={resources.coverGeometry}
          material={resources.coverFaces}
          position={[0, 0, -size.width_m / 2]}
          userData={{ book_id: book.id }}
        />
      </group>
    </group>
  );
}
