# Maneet Chatterjee — research portfolio

Personal academic and engineering portfolio at **https://maneetchatterjee.github.io/**.

A dependency-free static site for GitHub Pages. No package install, build step, analytics, or backend is required.

## Preview locally

```sh
python3 -m http.server 8000
```

Open `http://localhost:8000` from the repository root.

## Edit the portfolio

- `index.html`: research overview, recent news, selected projects, publications, experience, education, public profiles, and metadata.
- `assets/styles.css`: responsive layout, light/dark themes, and print styling.
- `assets/site.js`: theme toggle, active navigation, video players (muted autoplay only while visible; disabled for reduced motion and data saver), clip switching, and publication filters. All content, clips and project details work without JavaScript.
- `assets/theme.js`: applies the saved theme before first paint, with system preference as fallback.
- `media/`: web-encoded simulation clips (H.264, no audio, `faststart`) and WebP posters, re-encoded from the public MAM-Hand, SafeVLA-M, ShiftGuard and MoonBot repositories. Keep each clip under ~2 MB.
- `Images/`: research visuals only; the personal portrait is no longer hosted.
- `content/*.html`: redirects retain previously shared URLs.

The homepage focuses on public research milestones, project outputs, and professional profiles. It intentionally omits email, phone number, personal location, portrait, grade, certificates, and an unredacted CV. Two WACV 2027 main-conference papers are labeled accepted; the CVPR MONTI 2026 paper is described as a workshop paper. Simulation results retain their evaluation context.

## Content sources

- The November 2026 CV informed the research and publications updates. It is not hosted publicly because it contains personal contact information.
- [BMD-CD](https://arxiv.org/abs/2609.27149) and [INTR++](https://arxiv.org/abs/2610.37178) are publicly linked WACV 2027 works.
- [MONTI 2026](https://sites.google.com/view/monti2026/home) is identified as a CVPR workshop.
- [MAM-Hand](https://github.com/maneetchatterjee/MAM-Hand), [SafeVLA-M](https://github.com/maneetchatterjee/SafeVLA-M), [ShiftGuard](https://github.com/maneetchatterjee/ShiftGuard) and [MoonBot](https://github.com/maneetchatterjee/MoonBot) are linked public robotics research repositories; their metrics and scope notes follow each repository's README.
- The December 2026 robotics CV informed the project, experience and skills updates.
- The news timeline restores the feature of the earlier portfolio and updates it with recent professional milestones.

When updating, verify author order, venue, acceptance status, external links, and milestone dates. Avoid adding personal contact details, location, face photos, or an unredacted CV.

## Deployment

GitHub Pages serves the repository root from `main` using the existing configuration. Retain that configuration; this redesign needs no new hosting service.
