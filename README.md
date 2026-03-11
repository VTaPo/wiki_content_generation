# Wiki Outline Generation Pipeline
## Step 1: Initial Snippets Collection
- For each {concept}, create a list of broad-but-guided query patterns.
- Use OpenWeb Ninja real-time websearch tool to find real URLs for these queries (configure the number of returned URLs at 'num' in the step_1.yml file).
- Use Crawl4ai to extract snippets from the content of the pages returned by OWN.
## Step 2: Outline Generation
- Load the snippets from Step 1.
- Use them as evidence to create sections in the outline; a section is created only when there is supporting information for it.
## Step 3: Final Snippets Collection
- Each section name will act as a query and will have snippets collected similarly to Step 1.
- All snippets will be used for writing content later.
