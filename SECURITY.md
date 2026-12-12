# Security policy

## Reporting a vulnerability

Please do not open a public issue for security problems. Email
**jolicity2021@gmail.com** with a description and steps to reproduce. You will get
a reply within seven days.

## Scope and notes

- The REST API has no authentication or rate limiting. Put it behind a reverse
  proxy with authentication before exposing it to the internet.
- Uploads are limited to 10 MB and processed in memory; nothing is written to disk.
- Images are decoded with Pillow. Keep Pillow up to date.
- Faces are personal data in many jurisdictions (for example under the GDPR or
  Nigeria's NDPA). Get consent and follow local law when deploying.
