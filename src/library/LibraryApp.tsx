import { Canvas } from '@react-three/fiber';
import { useMemo, useRef, useState } from 'react';
import { ACESFilmicToneMapping, SRGBColorSpace } from 'three';
import type { LibraryBook } from '../types/book.ts';
import type { LibraryLayout } from '../types/layout.ts';
import { VIEW } from './config.ts';
import { FirstPersonControls } from './controls/FirstPersonControls.tsx';
import { ResponsiveFov } from './controls/ResponsiveFov.tsx';
import { LibraryInterior } from './furniture/LibraryInterior.tsx';
import { BookInteraction } from './interactions/BookInteraction.tsx';
import { createInteractionStore, type MoveInput, useInteractionState } from './interactions/interactionStore.ts';
import { OverlayRenderer } from './interactions/OverlayRenderer.tsx';
import { placeBooks } from './layout/placement.ts';
import { BookPanel } from './ui/BookPanel.tsx';
import { Joystick } from './ui/Joystick.tsx';

interface LibraryAppProps {
  libraryBooks: LibraryBook[];
  layout: LibraryLayout;
}

function supportsWebGL(): boolean {
  try {
    return document.createElement('canvas').getContext('webgl2') !== null;
  } catch {
    return false;
  }
}

function isTouchDevice(): boolean {
  return window.matchMedia('(pointer: coarse)').matches;
}

/** 3D の図書館の本体（描画・操作・オーバーレイ UI） */
export function LibraryApp({ libraryBooks, layout }: LibraryAppProps) {
  const store = useMemo(() => createInteractionStore(), []);
  const state = useInteractionState(store);
  const placements = useMemo(() => placeBooks(libraryBooks, layout), [libraryBooks, layout]);
  const titleById = useMemo(() => new Map(libraryBooks.map((libraryBook) => [libraryBook.book.id, libraryBook.book.title])), [libraryBooks]);
  const moveInput = useMemo<MoveInput>(() => ({ forward: 0, right: 0 }), []);
  const hoverLabelRef = useRef<HTMLDivElement>(null);
  const [webglAvailable] = useState(supportsWebGL);
  const [touch] = useState(isTouchDevice);

  if (!webglAvailable) {
    return (
      <div className="library-fallback">
        <p>この端末では 3D 表示（WebGL2）が使えません。</p>
        <p>
          <a href="/library/books/">本の一覧から読む</a>
        </p>
      </div>
    );
  }

  const activeBook = state.active_book_id ? libraryBooks.find((libraryBook) => libraryBook.book.id === state.active_book_id) : undefined;
  const holding = state.mode === 'holding' || state.mode === 'open';
  const hints = touch
    ? ['スティック: 移動', 'スワイプ: 見回す', 'タップ: 本を手に取る']
    : ['WASD・矢印: 移動', 'Shift: 早歩き', 'ドラッグ: 見回す', 'クリック: 本を手に取る', 'Esc: 本を戻す'];

  return (
    <div
      className="library-root"
      onPointerMove={(event) => {
        // ラベルをカーソルに追従させる（再描画を避けて DOM を直接動かす）
        hoverLabelRef.current?.style.setProperty('transform', `translate(${event.clientX + 16}px, ${event.clientY + 18}px)`);
      }}
    >
      <Canvas
        camera={{ fov: VIEW.vertical_fov_deg, near: 0.05, far: 40 }}
        dpr={touch ? [1, 1.5] : [1, 2]}
        gl={{ antialias: true, toneMapping: ACESFilmicToneMapping, outputColorSpace: SRGBColorSpace }}
      >
        <LibraryInterior layout={layout} />
        <BookInteraction libraryBooks={libraryBooks} placements={placements} store={store} />
        <FirstPersonControls layout={layout} store={store} moveInput={moveInput} />
        <ResponsiveFov />
        <OverlayRenderer />
      </Canvas>

      <div
        ref={hoverLabelRef}
        className="library-hover-label"
        hidden={state.mode !== 'exploring' || !state.hovered_book_id}
      >
        {state.hovered_book_id ? titleById.get(state.hovered_book_id) : ''}
      </div>

      {touch && state.mode === 'exploring' && <Joystick moveInput={moveInput} />}

      {state.mode === 'exploring' && (
        <ul className="library-hints" aria-label="操作方法">
          {hints.map((hint) => (
            <li key={hint}>{hint}</li>
          ))}
        </ul>
      )}

      {holding && (
        <div className="library-actions">
          <button type="button" onClick={() => store.transition(state.mode === 'open' ? 'holding' : 'open')}>
            {state.mode === 'open' ? '閉じる' : '開く'}
          </button>
          <button type="button" onClick={() => store.transition('returning')}>
            戻す
          </button>
          <span className="library-actions-hint">
            {state.mode === 'open' ? '' : touch ? 'ドラッグで回転・タップで開く' : 'ドラッグで回転・ホイールで遠近・クリックで開く'}
          </span>
        </div>
      )}

      {state.mode === 'open' && activeBook && <BookPanel libraryBook={activeBook} />}

      {state.paused && (
        <button type="button" className="library-pause" onClick={() => store.setPaused(false)}>
          <span className="library-pause-title">ちょっと休憩</span>
          <span>クリックで続きから</span>
        </button>
      )}
    </div>
  );
}
