# Expert review

This folder contains the review application, the 100 exported expert reviews reported in the manuscript, and the reviewer rubric in [REVIEW_GUIDE.md](REVIEW_GUIDE.md). The application is self-contained and does not depend on other repository folders.

| Content | Location |
|---|---|
| Next.js review application and input samples | `app/` |
| Exported Task A and Task B reviews | `results/` |
| Rating definitions and dashboard metrics | `REVIEW_GUIDE.md` |

## Run locally

The application uses Supabase for email/password authentication and review storage.
It requires Node.js 20.9 or newer.

```bash
cd app
npm ci
cp .env.example .env.local
```

Create a Supabase project, run `supabase/scripts/init.sql` in its SQL editor, and add the three values requested in `.env.local`. Create reviewer accounts under Supabase Authentication, then grant write access where needed:

```sql
update public.profiles
set can_review = true
where email = 'reviewer@example.com';
```

Load the supplied review items and start the application:

```bash
npm run ingest:dry
npm run ingest
npm run dev
```

Open `http://localhost:3000`. Authenticated users can view the review interface, guide, and dashboard; only profiles with `can_review = true` can save annotations. The ingestion script requires the Supabase service-role key locally.

## Deploy on Vercel

Import this repository into Vercel and set the project Root Directory to `expert-review/app`. Use the Next.js framework preset and add these environment variables:

- `NEXT_PUBLIC_SUPABASE_URL`
- `NEXT_PUBLIC_SUPABASE_ANON_KEY`

The service-role key is only needed for local ingestion and should not be configured in Vercel. Database setup, users, and review-item ingestion are completed in Supabase as described above. The lockfile pins the dependencies; the production build command is `npm run build`.
