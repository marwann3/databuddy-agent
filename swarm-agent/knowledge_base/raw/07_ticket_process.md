# Data request ticket process

## When to open a ticket
Open a ticket when a user needs data, a column, or a report that the current dataset does not provide, or when the user reports a data quality problem.

## Ticket fields
- Title: a short summary of the request.
- Description: what is needed and why.
- Priority: low, medium or high.
- Requester: who asked.

## Priority and target resolution time
- High: the request blocks a business decision this week. Target is 2 working days.
- Medium: needed for a planned report. Target is 5 working days. This is the default when the user does not say.
- Low: nice to have, goes to the backlog. Target is 10 working days.

## Ticket ids and statuses
Ticket ids look like DB-0001. A ticket has one of three statuses: open, in_progress, resolved.
Users can ask for the status of a ticket by its id, or ask for a list of tickets.

## Conversation rule
Before creating a ticket the assistant must know the title, the description and the priority. If something is missing, ask the user one short question, then create the ticket and report the ticket id.
