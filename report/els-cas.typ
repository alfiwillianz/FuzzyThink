// Elsevier CAS (cas-dc / cas-sc) Typst Template
// Converted from Elsevier's official els-cas-templates LaTeX bundle.
// Supports both double-column (cas-dc, default) and single-column (cas-sc) layouts.

#let _thm-counter = counter("cas-theorem")
#let _def-counter = counter("cas-definition")

#let theorem(title: none, body) = {
  _thm-counter.step()
  block(above: 0.7em, below: 0.7em, width: 100%)[
    *Theorem #context _thm-counter.display().*#if title != none [ (#title)] #emph(body)
  ]
}

#let lemma(title: none, body) = {
  _thm-counter.step()
  block(above: 0.7em, below: 0.7em, width: 100%)[
    *Lemma #context _thm-counter.display().*#if title != none [ (#title)] #emph(body)
  ]
}

#let definition(title: none, body) = {
  _def-counter.step()
  block(above: 0.7em, below: 0.7em, width: 100%)[
    *Definition #context _def-counter.display().*#if title != none [ (#title)] #body
  ]
}

#let proof(title: "Proof", body) = {
  block(above: 0.6em, below: 0.7em, width: 100%)[
    #emph[#title.] #body #h(1fr) $square$
  ]
}

/// Elsevier CAS booktabs table helper (caption above, top/mid/bottom rules, no vertical lines).
#let cas-table(
  caption: none,
  wide: false,
  columns: auto,
  align: auto,
  header: (),
  ..rows,
) = {
  let tbl = figure(
    kind: table,
    placement: if wide { top } else { auto },
    scope: if wide { "parent" } else { "column" },
    caption: caption,
    {
      set text(size: 7.8pt)
      set par(justify: false, leading: 0.45em)
      table(
        columns: columns,
        align: align,
        stroke: none,
        inset: (x: 4pt, y: 3.5pt),
        table.hline(stroke: 0.8pt + black),
        table.header(..header.map(h => strong(h))),
        table.hline(stroke: 0.45pt + black),
        ..rows,
        table.hline(stroke: 0.8pt + black),
      )
    },
  )
  tbl
}

/// Elsevier CAS figure helper (caption below, supports column or full-width parent span).
#let cas-figure(
  body,
  caption: none,
  wide: false,
) = {
  figure(
    kind: image,
    placement: if wide { top } else { auto },
    scope: if wide { "parent" } else { "column" },
    caption: caption,
    body,
  )
}

/// CRediT authorship contribution statement block.
#let print-credits(authors) = {
  let entries = authors.filter(a => a.at("credit", default: none) != none)
  if entries.len() > 0 {
    block(above: 1em, below: 0.7em)[
      #text(size: 10pt, weight: "bold")[CRediT authorship contribution statement]
      #v(0.3em)
      #set par(first-line-indent: 0pt, justify: true)
      #set text(size: 8.5pt)
      #for a in entries {
        [*#a.name:* #a.credit. ]
      }
    ]
  }
}

/// Author biography block (with optional photo).
#let author-bio(name: none, photo: none, body) = {
  block(above: 0.8em, below: 0.5em, breakable: false)[
    #set text(size: 8pt)
    #set par(first-line-indent: 0pt, justify: true, leading: 0.5em)
    #if photo != none {
      grid(
        columns: (22mm, 1fr),
        gutter: 4mm,
        photo,
        [#if name != none [*#name* ] #body],
      )
    } else {
      [#if name != none [*#name* ] #body]
    }
  ]
}

/// Main Elsevier CAS document template.
#let els-cas(
  title: [],
  short-title: none,
  authors: (),
  short-authors: none,
  affiliations: (),
  journal: "Elsevier",
  abstract: [],
  keywords: (),
  highlights: (),
  graphical-abstract: none,
  title-note: none,
  double-column: true,
  paper-size: "a4",
  lang: "en",
  body,
) = {
  let s-title = if short-title != none { short-title } else { title }
  let s-authors = if short-authors != none {
    short-authors
  } else if authors.len() > 0 {
    authors.at(0).name + if authors.len() > 1 { " et al." } else { "" }
  } else {
    ""
  }

  let body-font = ("New Computer Modern", "Libertinus Serif", "DejaVu Serif", "Georgia")

  set document(title: if type(title) == str { title } else { "" })
  set text(font: body-font, size: 9pt, lang: lang)

  // Optional Graphical Abstract front page
  if graphical-abstract != none {
    page(paper: paper-size, margin: 22mm, header: none, footer: none)[
      #text(size: 14pt)[Graphical Abstract]
      #v(0.6em)
      #text(size: 11pt, weight: "bold")[#title]
      #v(0.4em)
      #text(size: 9.5pt)[#authors.map(a => a.name).join(", ")]
      #v(1.2em)
      #graphical-abstract
    ]
  }

  // Optional Highlights front page
  if highlights.len() > 0 {
    page(paper: paper-size, margin: 22mm, header: none, footer: none)[
      #text(size: 14pt)[Highlights]
      #v(0.6em)
      #text(size: 11pt, weight: "bold")[#title]
      #v(0.4em)
      #text(size: 9.5pt)[#authors.map(a => a.name).join(", ")]
      #v(1em)
      #for item in highlights [
        - #item
      ]
    ]
  }

  set page(
    paper: paper-size,
    margin: (top: 21mm, bottom: 21mm, left: 16mm, right: 16mm),
    columns: if double-column { 2 } else { 1 },
    header-ascent: 7mm,
    footer-descent: 7mm,
    header: context {
      if counter(page).get().first() > 1 {
        align(center, text(size: 8pt, fill: luma(60))[#s-title])
      }
    },
    footer: context {
      let pg = counter(page).get().first()
      let total = counter(page).final().first()
      set text(size: 8pt, fill: luma(40))
      line(length: 100%, stroke: 0.45pt + luma(60))
      v(-0.55em)
      grid(
        columns: (1fr, auto),
        [#s-authors: #emph[Preprint submitted to #journal]],
        [Page #pg of #total],
      )
    },
  )

  set columns(gutter: 6.5mm)
  set par(justify: true, leading: 0.56em, first-line-indent: 1.1em, spacing: 0.56em)

  // Headings: Elsevier CAS numbered bold style
  set heading(numbering: "1.1.")
  show heading.where(level: 1): it => {
    v(0.8em, weak: true)
    block(sticky: true, below: 0.45em)[
      #set text(size: 10pt, weight: "bold")
      #set par(first-line-indent: 0pt, justify: false)
      #if it.numbering != none {
        counter(heading).display(it.numbering)
        h(0.45em)
      }
      #it.body
    ]
  }
  show heading.where(level: 2): it => {
    v(0.65em, weak: true)
    block(sticky: true, below: 0.35em)[
      #set text(size: 9.2pt, weight: "bold")
      #set par(first-line-indent: 0pt, justify: false)
      #if it.numbering != none {
        counter(heading).display(it.numbering)
        h(0.4em)
      }
      #it.body
    ]
  }
  show heading.where(level: 3): it => {
    v(0.45em, weak: true)
    block(sticky: true, below: 0.25em)[
      #set text(size: 9pt, style: "italic", weight: "bold")
      #set par(first-line-indent: 0pt, justify: false)
      #it.body
    ]
  }

  // Equations: left-aligned (fleqn) with right-aligned numbering
  set math.equation(numbering: "(1)")
  show math.equation.where(block: true): it => {
    block(width: 100%, above: 0.65em, below: 0.65em, inset: (left: 1em))[
      #align(left, it)
    ]
  }

  // Elsevier CAS Figure & Table Captions
  show figure.where(kind: table): set figure.caption(position: top)
  show figure.caption: it => {
    set text(size: 8pt)
    set par(justify: true, first-line-indent: 0pt, leading: 0.45em)
    if it.kind == table {
      align(left)[
        *#it.supplement #context it.counter.display(it.numbering)* \
        #it.body
      ]
    } else {
      align(left)[
        *#it.supplement #context it.counter.display(it.numbering):* #it.body
      ]
    }
  }

  // Bibliography styling
  show bibliography: it => {
    set text(size: 8pt)
    set par(justify: true, leading: 0.48em, spacing: 0.4em, first-line-indent: 0pt)
    it
  }

  // Full-width Elsevier CAS Front Matter
  let front-matter = {
    set par(first-line-indent: 0pt, justify: false)

    // Title
    [#text(size: 15.5pt, weight: "bold")[#title]#if title-note != none { super[⋆] }]
    v(0.55em)

    // Authors
    let author-els = authors.enumerate().map(((i, a)) => {
      let marks = ()
      for aff in a.at("affiliations", default: ()) {
        marks.push(str(aff))
      }
      if a.at("corresponding", default: false) {
        marks.push("*")
      }
      let sup-str = if marks.len() > 0 { super(marks.join(",")) } else { [] }
      let role-str = if a.at("role", default: none) != none { [ (#a.role)] } else { [] }
      [#a.name#sup-str#role-str]
    })
    text(size: 10pt)[
      #if author-els.len() == 1 {
        author-els.at(0)
      } else if author-els.len() == 2 {
        [#author-els.at(0) and #author-els.at(1)]
      } else if author-els.len() > 2 {
        [#author-els.slice(0, -1).join(", ") and #author-els.last()]
      }
    ]
    v(0.45em)

    // Affiliations
    for aff in affiliations {
      block(above: 0.12em, below: 0.12em)[
        #text(size: 8pt, style: "italic")[#super[#aff.id]#aff.text]
      ]
    }

    // Contact / Corresponding / Title note line
    let notes = ()
    if title-note != none {
      notes.push([#super[⋆]#title-note])
    }
    let cor-emails = authors
      .filter(a => a.at("email", default: none) != none)
      .map(a => [#a.email (#a.name)])
    if cor-emails.len() > 0 {
      notes.push([*Email:* #cor-emails.join("; ")])
    }
    if notes.len() > 0 {
      v(0.25em)
      text(size: 7.5pt, fill: luma(50))[#notes.join([  |  ])]
    }

    v(0.8em)

    // Signature Elsevier CAS Two-Column ARTICLE INFO + ABSTRACT Box
    line(length: 100%, stroke: 0.5pt + black)
    v(0.35em)
    grid(
      columns: (28%, 1fr),
      gutter: 6mm,
      // Left: ARTICLE INFO + Keywords
      {
        text(size: 7.5pt, weight: "semibold", tracking: 0.18em)[ARTICLE INFO]
        v(0.15em)
        line(length: 100%, stroke: 0.35pt + luma(80))
        v(0.35em)
        if keywords.len() > 0 {
          text(size: 8pt, style: "italic")[Keywords:]
          v(0.2em)
          set text(size: 7.8pt)
          set par(leading: 0.45em, spacing: 0.25em)
          for kw in keywords {
            block(above: 0.22em, below: 0.22em)[#kw]
          }
        }
      },
      // Right: ABSTRACT
      {
        text(size: 7.5pt, weight: "semibold", tracking: 0.18em)[ABSTRACT]
        v(0.15em)
        line(length: 100%, stroke: 0.35pt + luma(80))
        v(0.35em)
        set text(size: 8.3pt)
        set par(justify: true, leading: 0.52em, first-line-indent: 0pt)
        abstract
      },
    )
    v(0.35em)
    line(length: 100%, stroke: 0.5pt + black)
    v(0.9em)
  }

  if double-column {
    place(top, scope: "parent", float: true, front-matter)
  } else {
    front-matter
  }

  body
}
