/**
 * 書籍 ID から決まる [0, 1) の擬似乱数
 *
 * 配列の位置ではなく ID だけで決まるので、本を追加しても既存の本のばらつきは変わらない。
 *
 * Args:
 *   key: 書籍 ID など、乱数を固定したい対象の識別子
 *   salt: 用途ごとに系列を分けるための文字列
 */
export function stableRandom(key: string, salt: string): number {
  // FNV-1a 32bit
  let hash = 0x811c9dc5;
  const text = `${key}:${salt}`;
  for (let index = 0; index < text.length; index += 1) {
    hash ^= text.charCodeAt(index);
    hash = Math.imul(hash, 0x01000193);
  }
  return (hash >>> 0) / 0x100000000;
}

/** stableRandom を [min, max) に写像 */
export function stableRange(key: string, salt: string, min: number, max: number): number {
  return min + (max - min) * stableRandom(key, salt);
}
