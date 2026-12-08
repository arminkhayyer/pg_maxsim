#!/usr/bin/env bash
# Upgrade test: pg_maxsim 0.1.0 -> current version.
#
# Requires the released 0.1.0 install script in the server's extension directory, e.g.
#   git show v0.1.0:sql/pg_maxsim--0.1.0.sql > "$(pg_config --sharedir)/extension/pg_maxsim--0.1.0.sql"
# Connection settings come from the standard libpq environment (PGHOST, PGPORT, PGUSER).
set -euo pipefail

old_db="pg_maxsim_upgrade_$$"
new_db="pg_maxsim_fresh_$$"
psql_q() { psql -X -v ON_ERROR_STOP=1 -Atq "$@"; }

cleanup() {
    psql_q -d postgres -c "DROP DATABASE IF EXISTS $old_db" -c "DROP DATABASE IF EXISTS $new_db" || true
}
trap cleanup EXIT

expect() {
    local what="$1" got="$2" want="$3"
    if [ "$got" != "$want" ]; then
        echo "FAIL: $what: got '$got', expected '$want'" >&2
        exit 1
    fi
    echo "ok: $what"
}

psql_q -d postgres -c "CREATE DATABASE $old_db" -c "CREATE DATABASE $new_db"

# 1. With the new library loaded, a 0.1.0 installation keeps its 0.1.0 signatures and defaults.
psql_q -d "$old_db" <<'SQL'
CREATE EXTENSION pg_maxsim VERSION '0.1.0';
CREATE TABLE docs (id int, m multivec);
INSERT INTO docs
SELECT g, multivec_from_flat(64, (SELECT array_agg(sin(g * 7 + i * 0.3)::float4) FROM generate_series(1, 64 * 64) i))
FROM generate_series(1, 3) g;
-- 0.1.0 stored raw int8 codes verbatim, including -128
CREATE TABLE raw_codes (m multivec);
INSERT INTO raw_codes VALUES (multivec_from_int8(2, '\x80ff7f01'::bytea, 31.5));
SQL
expect "0.1.0 maxsim_localize keeps OmniEVIE defaults" \
    "$(psql_q -d "$old_db" -c "SELECT round((maxsim_localize('[[1,0],[0,1]]'::multivec, ARRAY[1,0]::float4[])).score::numeric, 3)")" "2.550"
expect "0.1.0 maxsim_localize treats NULL parameters as OmniEVIE defaults" \
    "$(psql_q -d "$old_db" -c "SELECT round((maxsim_localize('[[1,0],[0,1]]'::multivec, '[[1,0]]'::multivec, NULL, NULL, NULL, NULL)).score::numeric, 3)")" "2.550"
expect "0.1.0 maxsim_score reads float4 parameters" \
    "$(psql_q -d "$old_db" -c "SELECT round(maxsim_score('[[1,0],[0,1]]'::multivec, ARRAY[1,0, 0.6,0.8]::float4[], NULL, 0.38, 2.5, true)::numeric, 4)")" "2.2000"
expect "0.1.0 multivec_from_int8 reads a float4 scale" \
    "$(psql_q -d "$old_db" -c "SELECT multivec_from_int8(2, '\\x7f01'::bytea, 31.5)::text")" "[[127,1]]/31.5"

# 2. Update and check the new behaviour and the stored data.
psql_q -d "$old_db" -c "ALTER EXTENSION pg_maxsim UPDATE"
expect "updated version" \
    "$(psql_q -d "$old_db" -c "SELECT extversion FROM pg_extension WHERE extname = 'pg_maxsim'")" \
    "$(psql_q -d "$new_db" -c "SELECT default_version FROM pg_available_extensions WHERE name = 'pg_maxsim'")"
expect "maxsim_localize defaults to classic MaxSim after the update" \
    "$(psql_q -d "$old_db" -c "SELECT round((maxsim_localize('[[1,0],[0,1]]'::multivec, ARRAY[1,0]::float4[])).score::numeric, 3)")" "1.000"
expect "float8 parameters bind after the update" \
    "$(psql_q -d "$old_db" -c "SELECT round(maxsim_score('[[1,0],[0,1]]'::multivec, ARRAY[1,0, 0.6,0.8]::float4[], NULL, 0.38::float8, 2.5::float8, true)::numeric, 4)")" "2.2000"
expect "0.1.0 codes of -128 survive text output and input after the update" \
    "$(psql_q -d "$old_db" -c "SELECT m::text || ' ' || (m::text::multivec::text = m::text) FROM raw_codes")" "[[-128,-1],[127,1]]/31.5 true"
expect "data stored by 0.1.0 is readable" \
    "$(psql_q -d "$old_db" -c "SELECT count(*) FROM docs WHERE multivec_k(m) = 64 AND maxsim_int8(m, m) > 63 AND m::text::multivec::text = m::text")" "3"

# 3. The updated extension must be identical to a fresh install.
psql_q -d "$new_db" -c "CREATE EXTENSION pg_maxsim"
catalog_sql=$(cat <<'SQL'
SELECT pg_describe_object(d.classid, d.objid, 0) || ': ' ||
       CASE d.classid
           WHEN 'pg_proc'::regclass THEN pg_get_functiondef(d.objid)
           WHEN 'pg_operator'::regclass THEN
               (SELECT format('%s -> %s', o.oprcode::regprocedure, o.oprresult::regtype) FROM pg_operator o WHERE o.oid = d.objid)
           WHEN 'pg_type'::regclass THEN
               (SELECT format('len=%s align=%s storage=%s in=%s out=%s recv=%s send=%s cols=%s',
                              t.typlen, t.typalign, t.typstorage, t.typinput, t.typoutput, t.typreceive, t.typsend,
                              (SELECT string_agg(a.attname || ' ' || format_type(a.atttypid, a.atttypmod), ', ' ORDER BY a.attnum)
                                 FROM pg_attribute a WHERE a.attrelid = t.typrelid AND a.attnum > 0))
                  FROM pg_type t WHERE t.oid = d.objid)
           ELSE ''
       END
FROM pg_depend d
WHERE d.refclassid = 'pg_extension'::regclass
  AND d.refobjid = (SELECT oid FROM pg_extension WHERE extname = 'pg_maxsim')
  AND d.deptype = 'e'
ORDER BY 1
SQL
)
if ! diff -u <(psql_q -d "$new_db" -c "$catalog_sql") <(psql_q -d "$old_db" -c "$catalog_sql"); then
    echo "FAIL: updated extension differs from a fresh install (diff above: fresh vs updated)" >&2
    exit 1
fi
echo "ok: updated extension matches a fresh install ($(psql_q -d "$new_db" -c "SELECT count(*) FROM pg_depend WHERE refclassid = 'pg_extension'::regclass AND deptype = 'e' AND refobjid = (SELECT oid FROM pg_extension WHERE extname = 'pg_maxsim')") objects)"
echo "UPGRADE TEST PASSED"
