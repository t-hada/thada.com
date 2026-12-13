/** .reveal 要素が画面に入ったら is-visible を付けて表示 */
const elements = document.querySelectorAll<HTMLElement>('.reveal');
if ('IntersectionObserver' in window) {
  const observer = new IntersectionObserver(
    (entries) => {
      for (const entry of entries) {
        if (!entry.isIntersecting) continue;
        entry.target.classList.add('is-visible');
        observer.unobserve(entry.target);
      }
    },
    { rootMargin: '0px 0px -12% 0px', threshold: 0.08 },
  );
  for (const element of elements) observer.observe(element);
} else {
  for (const element of elements) element.classList.add('is-visible');
}
