// Sticky nav shadow on scroll
const nav = document.getElementById('nav');
const onScroll = () => nav.classList.toggle('is-scrolled', window.scrollY > 8);
onScroll();
window.addEventListener('scroll', onScroll, { passive: true });

// Mobile menu toggle
const toggle = document.getElementById('navToggle');
const links = document.querySelector('.nav__links');
toggle?.addEventListener('click', () => links.classList.toggle('is-open'));
links?.querySelectorAll('a').forEach((a) =>
  a.addEventListener('click', () => links.classList.remove('is-open'))
);

// Reveal-on-scroll animations
const revealTargets = document.querySelectorAll(
  '.card, .mode, .step, .stack__group, .bench tbody tr, .section__head'
);
revealTargets.forEach((el) => el.classList.add('reveal'));

if ('IntersectionObserver' in window) {
  const io = new IntersectionObserver(
    (entries) => {
      entries.forEach((entry, i) => {
        if (entry.isIntersecting) {
          entry.target.style.transitionDelay = `${Math.min(i * 40, 200)}ms`;
          entry.target.classList.add('is-visible');
          io.unobserve(entry.target);
        }
      });
    },
    { threshold: 0.12 }
  );
  revealTargets.forEach((el) => io.observe(el));
} else {
  revealTargets.forEach((el) => el.classList.add('is-visible'));
}
