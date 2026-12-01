# Decision type rules

These are the rules used to assign one of the eight types to every decision in `decisions.jsonl.gz`.
The rule sheet below is the text both classifier models received verbatim (a blind gpt-5-mini label,
confirmed by gpt-5.5 at high confidence); the authors approved the rules. Definitions follow Table 1 of the paper.

## Rule 0. Decide the type by what the alternatives differ in

Every decision lists two or more alternatives. Put them side by side and ask what changes between them. The first words
of the decision question ("Which column ...") and the SQL clause that implements the choice (JOIN, WHERE, COUNT, GROUP BY)
do not decide the type.

## The eight types

Data Grounding (how the question's words reach the stored data)
- **Column** - which stored field (or table) represents the requested concept?
- **Value** - which stored value (literal, code, spelling) represents the requested concept?
- **Format** - how should a stored value's unit, data type or encoding be interpreted (text vs number, cents vs dollars, date stored as text, list/JSON encoding)?
- **Linkage** - which keys and paths connect the relevant records, and how are they matched (key choice, join path, case-insensitive or name-based matching)?

Answer Specification (what answer is asked for)
- **Entity** - what counts as one entity when several records refer to it (count patients once vs once per lab row; same person under two ids)?
- **Scope** - which records, periods, states and unmatched entities are included in the population?
- **Calculation** - which measure or formula is computed over that population (average vs weighted average, ratio definition, growth formula, scaling a fraction to a percentage, rounding that changes the value)?
- **Output** - which attributes and result groups are returned, and in what order (returned columns, one row per X, grouping keys of returned rows, ranking, ties in a top-k, substantive ordering)?

## Boundary rules between neighbouring types (one example each)

1. **Column vs Value.** If the alternatives name different fields, it is Column. If the field is settled (the alternatives use the same field, or the column mapping given to the solver names exactly one field for the phrase) and what remains open is the stored value or literal, it is Value.
   Example: `County Name = 'Alameda'` vs `County Code = '01'` -> Column. `County Name = 'Alameda'` vs `County Name = 'Alameda County'` -> Value.
2. **Value vs Format.** Choosing which stored literal stands for a named concept is Value. Reading how values are stored (type, unit, encoding, date text layout) is Format, even when a literal is written in the SQL.
   Example: `gender = 'F'` vs `gender = 'Female'` -> Value. `amount` holds cents, so divide by 100 vs use as dollars -> Format. Compare `'2017'` as text vs as an integer year -> Format.
3. **Linkage vs Entity.** Which key or path connects two tables is Linkage. Whether the rows multiplied by that join count once per entity is Entity.
   Example: join `orders.cust_id = customers.id` vs join on customer name -> Linkage. After the join, count customers once vs count each order row -> Entity.
4. **Entity vs Calculation.** What one counted unit is (distinct patients vs lab rows, distinct subject ids vs catalog-year rows) is Entity, even though COUNT or COUNT(DISTINCT) implements it. Which statistic or formula is applied to a fixed set of units (AVG vs SUM, mean of per-group means vs pooled mean) is Calculation.
   Example: `COUNT(DISTINCT patient_id)` vs `COUNT(*)` over joined lab rows -> Entity. `AVG(score)` vs `SUM(score)/COUNT(*) over all students incl. missing` -> Calculation.
5. **Scope vs Calculation.** If the alternatives differ in which records the measure ranges over (filters, periods, states, the denominator's population), it is Scope. If the records are the same and the formula differs, it is Calculation.
   Example: share of male patients among all patients vs among patients with a lab test -> Scope. Percentage as count ratio vs as ratio of sums -> Calculation.
6. **Scope vs Value.** If the concept is fixed and the alternatives differ only in which stored literal spells it, it is Value. If the alternatives differ in which states/categories/periods belong to the requested population (add 'pending' to 'active', fiscal vs calendar year, include closed schools), it is Scope.
   Example: status `'Active'` vs `'ACTIVE'` -> Value. Status `'Active'` only vs `'Active'` or `'On leave'` -> Scope.
7. **Scope vs Linkage (unmatched rows).** Whether entities without a matching record are kept (inner vs outer join, NULL handling of missing partners) is Scope, even though a JOIN implements it.
   Example: list all departments including those with no employees vs only departments with employees -> Scope.
8. **Output vs Entity.** The grouping keys and grain of the RETURNED rows (one row per customer vs per order; how many rows come back when there are ties) are Output. The unit counted inside an aggregate is Entity.
   Example: return one row per building vs per room -> Output. Number of students counted once vs once per enrollment -> Entity.
9. **Output vs Calculation.** The value of a returned measure (fraction vs percentage, rounded vs unrounded, which formula) is Calculation. Which attributes come back, how rows are grouped, ranked or ordered is Output.
   Example: return 0.25 vs 25 -> Calculation. Return the name and the count vs the count only -> Output. RANK vs ROW_NUMBER for ties in a ranking -> Output.
10. **Column vs Output ("which column is returned").** If the question names the attribute to return and what is open is which stored field represents it, it is Column. If what is open is whether an attribute is returned at all, or which extra attributes or groups appear, it is Output.
    Example: "return the professor's name": `FULL_NAME` vs `FIRST_NAME || LAST_NAME` -> Column. Return the id together with the name vs the name only -> Output.
11. **Column vs Entity (identifier choice).** If the alternatives choose which identifier decides whether records are the same entity (count or group students by email vs by full name; materials by catalog key vs by title text; departments by code vs by name, where one name can cover two codes), it is Entity, even though each alternative names a different field. Column is for the field that represents a requested concept being filtered, compared or returned.
    Example: count distinct `EMAIL_ADDRESS` vs distinct `FULL_NAME` as "students" -> Entity. "the student's email" is `EMAIL_ADDRESS` vs `ALT_EMAIL` -> Column.
12. **Output vs Entity (grouping).** Following rules 8 and 11: if the alternatives differ in the level of the returned groups (per department vs per school; per building vs per room), it is Output. If the level is the same and the alternatives differ in which identifier makes two records one group (code vs displayed name), it is Entity.
    Example: totals per department vs per department and level -> Output. Group departments by `DEPT_CODE` vs by `DEPT_NAME` -> Entity.
13. **Format vs Calculation.** How a stored value is encoded or stored (unit, type, text layout) is Format. How a measure is defined over values (string length in characters vs bytes; duration in minutes vs hours for a returned number) is Calculation.
    Example: `duration` column stores seconds -> Format. Report session length in hours vs minutes -> Calculation. `CHAR_LENGTH` vs `LENGTH` (bytes) -> Calculation.

## Other fixed rules
- A matching key is Linkage even though it is a column.
- Which date attribute represents the requested concept (order date vs ship date) is Column; the period bounds applied to it are Scope.
- Information read from a table name instead of a column (year-suffixed tables) is Column.
- Text vs numeric interpretation of stored values is Format.

## Bundled decisions
If one decision packs two independently variable choices (for example a column choice and a value choice written as one alternative pair, where each could change separately), mark it bundled. Still give ONE type: when the column is already settled by the input, give the type of the part that remains open; otherwise give the LATER type in this order: Column < Value < Format < Linkage < Entity < Scope < Calculation < Output.
