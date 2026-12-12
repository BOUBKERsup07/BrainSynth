# Reverse engineering — Oakmere / Webild « Landscaping Services »

> Analyse du 23/11/2026.
> La page `webild.io/templates/landscaping-services` n'est qu'une coquille Next.js qui affiche le template
> dans un aperçu hébergé sur **`webild-mcp-components.vercel.app/templates/landscaping-services`**.
> C'est cette application qui a été analysée : bundle Vite, chunk de page `page-DyIcNRtQ2.js`,
> thème `theme-z-Xqk_7K.css`, composants, et capture pleine page à 1440px.
> ⚠️ Template Webild (plateforme commerciale). La reconstruction (`index.html`) utilise un code
> original, des visuels en dégradés CSS et une marque fictive (« Sauge »).

---

## 1. Stack technique

| Élément | Détail |
|---|---|
| App | **React 19 + Vite**, SPA (`<div id="root">`), route `/templates/landscaping-services` chargée en lazy |
| CSS | **Tailwind CSS v4.2** + variables de thème **style shadcn/ui** (`--background`, `--card`, `--primary`…) |
| Smooth scroll | **Lenis** (`lenis-react`, `<ReactLenis root>`) — la classe `lenis` est posée sur `<html>` |
| Animations | **Framer Motion** (`AnimatePresence`, `AppearOnScroll`, `WordByWordReveal`) + **GSAP / ScrollTrigger** (cartes empilées, parallaxe) |
| Icônes | **Lucide** (`star`, `arrow-up-right`, `plus`) |
| Police | **Inter Tight** (Google Fonts) — utilisée aussi comme `--font-serif` |
| Contenu | Template « data-driven » : la page n'est qu'une liste de composants + props (textes, images) |

### Composants assemblés (dans l'ordre)
```
NavbarFullscreenStatic   logo « Oakmere », 5 liens, CTA « Call Now »
HeroStatementOverlay     #hero        textAnimation: slide-up
AboutTestimonial         #about       citation + vidéo
FeaturesStackingCards    #services    4 cartes empilées
TeamGlassCards           #why-us      3 cartes image + légende en verre
TeamOverlayCards         #team        3 cartes équipe + pastille rôle
TestimonialAvatarCard    #testimonials preuve sociale + avatars
FaqTwoColumn             #faq         6 questions sur 2 colonnes
ContactSplitForm         #contact     formulaire + image
FooterSimple             3 colonnes de liens + copyright
```
> C'est un **design system modulaire** : les mêmes composants servent à tous les templates Webild ;
> seul le fichier de thème (palette, police, rayon) change.

---

## 2. Direction artistique

**Nature, calme, premium, « organique moderne ».**
- Palette **lin / sable / vert forêt** : aucun blanc pur ni noir pur. Le fond est un lin chaud (`#f3f0e9`), les blocs sont sable (`#e9e4d8`) et l'encre est un vert presque noir (`#1e2a22`).
- La **photographie** (jardins, végétation) apporte toute la couleur ; l'interface reste discrète.
- **Grands rayons** (20px) sur toutes les cartes et images → douceur.
- **Verre dépoli** : carte d'avis dans le hero, légendes sur les photos, pastilles « rôle ».
- Mise en page **centrée**, très aérée : tag pill → grand titre → sous-titre, puis contenu sur 1 152px max.
- Typo **Inter Tight 500**, tracking -0.03em, titres en `text-balance`.

---

## 3. Design tokens (voir `tokens.css`)

### Couleurs
| Token | Valeur | Rôle |
|---|---|---|
| `--background` | `#f3f0e9` | fond de page |
| `--foreground` / `--primary` | `#1e2a22` | texte, boutons, footer |
| `--card` | `#e9e4d8` | cartes, blocs |
| `--secondary` | `#e4ded0` | variantes |
| `--muted` | `#e2e0d9` | fonds atténués |
| `--muted-foreground` | `#49524a` | texte secondaire |
| `--accent` | `#6d7d5f` | vert sauge : point animé, survols |
| `--border` | `#d3d2cb` | filets, champs |

### Typographie
| Rôle | Classes Tailwind | Valeur à 1440px |
|---|---|---|
| Titre hero | `text-4xl md:text-6xl 2xl:text-7xl leading-[1.15] font-semibold` → rendu en 500 | ≈ 60px |
| Titre de section | `text-3xl md:text-5xl 2xl:text-6xl leading-[1.15]` | ≈ 48px |
| Titre de carte | `text-3xl md:text-5xl font-medium leading-[1.05]` | ≈ 48px |
| Lead | `text-base md:text-lg 2xl:text-xl leading-snug text-balance` | 18px |
| Tag | `px-3 py-1 text-sm card rounded` | 14px |
| Bouton | `h-10 px-6 text-sm uppercase font-500 rounded-full` | 14px |

Règle globale : `h1…h6 { font-weight: 500; letter-spacing: -.03em }` (même si la classe dit `font-semibold`).

### Formes & espacements
- `--radius: 1.25rem` (20px) pour `.rounded` → cartes, images, champs de formulaire.
- Boutons et tags : `border-radius: 999px`.
- Conteneur : `max-w-6xl px-6 mx-auto` (1 152px).
- Sections espacées de ~`py-20` (80px) ; cartes empilées séparées de `6vh`.

---

## 4. Section par section

| # | Section | Construction |
|---|---|---|
| 1 | **Navbar** | Logo texte blanc à gauche ; à droite pill « CALL NOW » vert foncé + bouton rond burger (ouvre un menu plein écran). Position fixe au-dessus du hero. |
| 2 | **Hero** (`h-svh`) | Photo plein écran en parallaxe. Voile flou **ellipse sombre en bas à gauche** : `backdrop-blur-md bg-black/35` masqué par `radial-gradient(circle, black 25%, transparent 65%)` → lisibilité du texte sans assombrir toute l'image. Tag avec **point vert pulsé** (`animate-ping`), titre blanc, 2 boutons (plein + verre). À droite : **carte d'avis** sable (5 étoiles, texte, avatar) qui fait défiler 2 avis (`AnimatePresence`). |
| 3 | **About** | Carte sable 2/3 avec icône guillemets en coin (carré vert foncé arrondi), tag, grande citation, auteur `James Carter • Lead Designer` ; à droite une vidéo arrondie. |
| 4 | **Services** | Titre centré puis **4 cartes empilées sticky** (`sticky top-[12.5vh] h-[75vh]`), 2 colonnes : numéro `(01)` en haut, titre + texte en bas à gauche, image en parallaxe à droite. GSAP réduit l'échelle de la carte précédente quand la suivante arrive (`origin-top`). |
| 5 | **Why us** | 3 cartes photo verticales, légende en bas sur dégradé flou (titre + phrase). |
| 6 | **Team** | 3 cartes photo ; en bas une barre en **verre clair** avec le nom + pastille noire du rôle. |
| 7 | **Témoignages** | Grande carte sable centrée : tag, phrase-titre, bouton, pile de 4 avatars qui se chevauchent. |
| 8 | **FAQ** | Carte sable contenant 6 questions en **2 colonnes**, chaque question dans une carte claire avec bouton rond `+` noir. |
| 9 | **Contact** | Split : formulaire dans une carte sable (champs pilule claire, textarea arrondie, bouton pleine largeur) + image arrondie. |
| 10 | **Footer** | Fond `--foreground` (vert foncé), logo, 3 colonnes (Services / Company / Contact), filet, copyright + lien. |

---

## 5. Animations

| Effet | Source | Paramètres |
|---|---|---|
| Smooth scroll | Lenis | scroll inertiel sur toute la page |
| **Mot par mot** (`textAnimation: "slide-up"`) | `WordByWordReveal` | chaque mot : `opacity 0 → 1`, `y 50% → 0`, durée 0.6s, décalé |
| Apparition des blocs | `AppearOnScroll` | `y 20–60px → 0`, opacité, 0.6–1.3s, `ease [.22,1,.36,1]`, déclenchée à 20% de visibilité (`margin -8%`) |
| Cartes empilées | GSAP + ScrollTrigger | `position: sticky` + `scale` de la carte précédente |
| Parallaxe | `ParallaxImage` | images du hero et des cartes qui bougent moins vite que le scroll |
| Rotation d'avis | `AnimatePresence` | fondu/glissement entre 2 avis dans la carte du hero |
| Point « live » | Tailwind `animate-ping` | halo `bg-accent` qui pulse |
| Survol bouton | CSS | petit décalage `translate-x` (6px) et changement de couleur |

---

## 6. Recettes pour reproduire

1. **Palette shadcn** : déclarer les variables sur `:root`, ne jamais utiliser de couleur en dur dans les composants.
2. **Voile hero** : grand div absolu `w: max(180vw,170svh)`, ancré en bas à gauche et décalé de -50%/+50%, avec `backdrop-filter: blur(12px)`, fond noir 35% et `mask-image: radial-gradient(circle, #000 25%, transparent 65%)`.
3. **Cartes empilées** : chaque carte en `position: sticky; top: 12.5vh; height: 75vh`, puis `scale(1 - 0.05 × progression)` sur la carte recouverte.
4. **Carte dans une carte** : fond `color-mix(in srgb, var(--background) 78%, transparent)` + `backdrop-filter: blur(12px)` + `box-shadow: inset 0 0 0 1px …`.
5. **Mot par mot** : découper le titre en `<span>` par mot (`overflow: hidden` + `<span>` interne translaté), puis ajouter une classe à l'entrée dans l'écran avec un `transition-delay` croissant.
6. **Point pulsé** : deux cercles superposés, celui du dessous animé en `scale(2)` + `opacity 0`.

---

## 7. Fichiers de ce dossier

| Fichier | Contenu |
|---|---|
| `REVERSE-ENGINEERING.md` | ce rapport |
| `tokens.css` | palette, typo, layout, rayons, verre, mouvement |
| `index.html` | reconstruction HTML/CSS/JS vanilla (marque fictive « Sauge », visuels CSS) |
