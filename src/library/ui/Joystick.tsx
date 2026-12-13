import { type PointerEvent, useRef, useState } from 'react';
import { JOYSTICK } from '../config.ts';
import type { MoveInput } from '../interactions/interactionStore.ts';

/** タッチ端末で歩くための画面左下のスティック。倒した向きと量を moveInput に書き込む */
export function Joystick({ moveInput }: { moveInput: MoveInput }) {
  const baseRef = useRef<HTMLDivElement>(null);
  const activePointer = useRef<number | null>(null);
  const [knob, setKnob] = useState({ x_px: 0, y_px: 0 });

  const update = (event: PointerEvent<HTMLDivElement>) => {
    const base = baseRef.current;
    if (!base) return;
    const rect = base.getBoundingClientRect();
    const offset_x_px = event.clientX - (rect.left + rect.width / 2);
    const offset_y_px = event.clientY - (rect.top + rect.height / 2);
    const distance_px = Math.hypot(offset_x_px, offset_y_px);
    const scale = distance_px > JOYSTICK.radius_px ? JOYSTICK.radius_px / distance_px : 1;
    const x_px = offset_x_px * scale;
    const y_px = offset_y_px * scale;
    setKnob({ x_px, y_px });
    moveInput.right = x_px / JOYSTICK.radius_px;
    moveInput.forward = -y_px / JOYSTICK.radius_px;
  };
  const release = () => {
    activePointer.current = null;
    setKnob({ x_px: 0, y_px: 0 });
    moveInput.right = 0;
    moveInput.forward = 0;
  };

  return (
    <div
      ref={baseRef}
      className="library-joystick"
      aria-hidden="true"
      onPointerDown={(event) => {
        activePointer.current = event.pointerId;
        update(event);
        event.currentTarget.setPointerCapture(event.pointerId);
      }}
      onPointerMove={(event) => {
        if (activePointer.current === event.pointerId) update(event);
      }}
      onPointerUp={release}
      onPointerCancel={release}
    >
      <div className="library-joystick-knob" style={{ transform: `translate(${knob.x_px}px, ${knob.y_px}px)` }} />
    </div>
  );
}
