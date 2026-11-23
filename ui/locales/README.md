# Translation catalogs

`en.json` is runtime data and must be shipped with both source and frozen
releases. Keep serialized field names, model names, and paths out of this
catalog. UI source text remains the stable lookup key during the compatibility
phase; a later major release can migrate those keys to explicit message IDs.
