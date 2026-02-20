"""Broadcast channel posting logic."""

from __future__ import annotations

import structlog
from telegram import Bot
from telegram.constants import ParseMode

from config.settings import settings

logger = structlog.get_logger()


class ChannelPoster:
    """Posts messages and images to the broadcast Telegram channel."""

    def __init__(self, bot: Bot, channel_id: str | None = None):
        self.bot = bot
        self.channel_id = channel_id or settings.telegram_channel_id

    async def post_message(self, text: str, reply_markup=None) -> bool:
        """Post an HTML message to the channel."""
        try:
            await self.bot.send_message(
                chat_id=self.channel_id,
                text=text,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
                disable_web_page_preview=True,
            )
            logger.info("channel_message_sent", channel=self.channel_id)
            return True
        except Exception:
            logger.exception("channel_message_failed", channel=self.channel_id)
            return False

    async def post_image(
        self,
        image: bytes,
        caption: str = "",
        reply_markup=None,
    ) -> bool:
        """Post an image (BytesIO buffer) to the channel with optional caption."""
        from io import BytesIO

        try:
            buf = BytesIO(image)
            buf.name = "chart.png"
            await self.bot.send_photo(
                chat_id=self.channel_id,
                photo=buf,
                caption=caption,
                parse_mode=ParseMode.HTML,
                reply_markup=reply_markup,
            )
            logger.info("channel_image_sent", channel=self.channel_id)
            return True
        except Exception:
            logger.exception("channel_image_failed", channel=self.channel_id)
            return False

    async def post_prediction(self, text: str, reply_markup=None) -> bool:
        """Post a prediction alert to the channel."""
        return await self.post_message(text, reply_markup=reply_markup)

    async def post_daily_digest(self, text: str) -> bool:
        """Post the daily digest."""
        return await self.post_message(text)

    async def post_weekly_report(self, text: str, chart: bytes | None = None) -> bool:
        """Post a weekly report, optionally with a calibration chart."""
        if chart:
            await self.post_image(chart, caption=text[:1024])
            return True
        return await self.post_message(text)
