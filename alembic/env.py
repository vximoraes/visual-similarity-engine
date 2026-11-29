from alembic import context
from sqlalchemy.engine import Connection

from app.db import criar_engine, rodar
from app.models import Base

target_metadata = Base.metadata


def migrar(conexao: Connection) -> None:
    context.configure(connection=conexao, target_metadata=target_metadata)
    with context.begin_transaction():
        context.run_migrations()


async def online() -> None:
    engine = criar_engine()
    async with engine.connect() as conexao:
        await conexao.run_sync(migrar)
    await engine.dispose()


rodar(online())
