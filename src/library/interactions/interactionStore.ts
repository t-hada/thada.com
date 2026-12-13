import { useSyncExternalStore } from 'react';

/**
 * 本とのインタラクションの状態遷移
 *
 * exploring → taking → holding ⇄ open → returning → exploring
 * 取り出し・返却のアニメーション中は入力を受け付けない。
 */
export type InteractionMode = 'exploring' | 'taking' | 'holding' | 'open' | 'returning';

export interface InteractionState {
  mode: InteractionMode;
  /** 手に取っている本（exploring 中は null） */
  active_book_id: string | null;
  /** カーソルが乗っている本（exploring 中のみ） */
  hovered_book_id: string | null;
  /** ウィンドウを離れたときの休憩中 */
  paused: boolean;
}

const ALLOWED_TRANSITIONS: Record<InteractionMode, InteractionMode[]> = {
  exploring: ['taking'],
  taking: ['holding'],
  holding: ['open', 'returning'],
  open: ['holding', 'returning'],
  returning: ['exploring'],
};

type Listener = () => void;

export interface InteractionStore {
  getState: () => InteractionState;
  subscribe: (listener: Listener) => () => void;
  /** 許可された遷移のときだけ状態を変え、変えたかを返す */
  transition: (mode: InteractionMode, active_book_id?: string | null) => boolean;
  setHovered: (book_id: string | null) => void;
  setPaused: (paused: boolean) => void;
}

export function createInteractionStore(): InteractionStore {
  let state: InteractionState = { mode: 'exploring', active_book_id: null, hovered_book_id: null, paused: false };
  const listeners = new Set<Listener>();
  const update = (next: InteractionState) => {
    state = next;
    for (const listener of listeners) listener();
  };
  return {
    getState: () => state,
    subscribe: (listener) => {
      listeners.add(listener);
      return () => listeners.delete(listener);
    },
    transition: (mode, active_book_id) => {
      if (!ALLOWED_TRANSITIONS[state.mode].includes(mode)) return false;
      const book_id = mode === 'exploring' ? null : (active_book_id ?? state.active_book_id);
      update({ ...state, mode, active_book_id: book_id, hovered_book_id: null });
      return true;
    },
    setHovered: (book_id) => {
      if (state.hovered_book_id !== book_id) update({ ...state, hovered_book_id: book_id });
    },
    setPaused: (paused) => {
      if (state.paused !== paused) update({ ...state, paused, hovered_book_id: null });
    },
  };
}

export function useInteractionState(store: InteractionStore): InteractionState {
  return useSyncExternalStore(store.subscribe, store.getState, store.getState);
}

/** 画面上のスティックからの移動入力（-1〜1） */
export interface MoveInput {
  forward: number;
  right: number;
}
