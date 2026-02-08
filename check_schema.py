import psycopg2
from psycopg2.extras import RealDictCursor

conn = psycopg2.connect(
    host='pg-22e31b3c-framessys01-cee4.g.aivencloud.com',
    port=21352,
    database='frames_db',
    user='avnadmin',
    password='i3ev5itvj7pzb2u8'
)

cur = conn.cursor(cursor_factory=RealDictCursor)

# Check users table schema
cur.execute("""
    SELECT column_name, data_type 
    FROM information_schema.columns 
    WHERE table_name='users'
    ORDER BY ordinal_position
""")

print('Columns in users table:')
for row in cur.fetchall():
    print(f'  - {row["column_name"]}: {row["data_type"]}')

# Check some sample data
cur.execute("SELECT * FROM users LIMIT 3")
print('\nSample user data:')
for row in cur.fetchall():
    print(row)

cur.close()
conn.close()
