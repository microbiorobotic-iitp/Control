"""Explicit Qt theme for both GUIs (the desktop theme is dark on the lab laptop; a light, consistent look is
preferred for the lab).  Imported lazily by the entry points only; nothing else in shared/ touches Qt."""
from __future__ import annotations


def apply_theme(app, theme: str = 'light'):
    """theme: 'light' (default), 'dark' or 'system' (leave Qt's platform theme alone)."""
    if theme == 'system':
        return
    from PyQt5.QtGui import QColor, QPalette
    from PyQt5.QtWidgets import QStyleFactory
    app.setStyle(QStyleFactory.create('Fusion'))
    p = QPalette()
    if theme == 'light':
        c = dict(window='#f3f4f6', base='#ffffff', alt='#eef0f3', text='#1f2328', button='#e9ebee', btext='#1f2328',
                 highlight='#2f6fdb', htext='#ffffff', link='#1a56c4', tooltip_base='#ffffdc', disabled='#9aa0a6', mid='#c8ccd1')
    else:
        c = dict(window='#2b2b2b', base='#1e1e1e', alt='#262626', text='#e6e6e6', button='#3a3a3a', btext='#e6e6e6',
                 highlight='#3d7bd9', htext='#ffffff', link='#7fb0ff', tooltip_base='#3a3a3a', disabled='#7a7a7a', mid='#505050')
    p.setColor(QPalette.Window, QColor(c['window']))
    p.setColor(QPalette.WindowText, QColor(c['text']))
    p.setColor(QPalette.Base, QColor(c['base']))
    p.setColor(QPalette.AlternateBase, QColor(c['alt']))
    p.setColor(QPalette.ToolTipBase, QColor(c['tooltip_base']))
    p.setColor(QPalette.ToolTipText, QColor(c['text']))
    p.setColor(QPalette.Text, QColor(c['text']))
    p.setColor(QPalette.Button, QColor(c['button']))
    p.setColor(QPalette.ButtonText, QColor(c['btext']))
    p.setColor(QPalette.BrightText, QColor('#ff0000'))
    p.setColor(QPalette.Highlight, QColor(c['highlight']))
    p.setColor(QPalette.HighlightedText, QColor(c['htext']))
    p.setColor(QPalette.Link, QColor(c['link']))
    p.setColor(QPalette.Mid, QColor(c['mid']))
    for role in (QPalette.Text, QPalette.ButtonText, QPalette.WindowText):
        p.setColor(QPalette.Disabled, role, QColor(c['disabled']))
    app.setPalette(p)
    app.setStyleSheet('QToolTip { color: %s; background-color: %s; border: 1px solid %s; }' % (c['text'], c['tooltip_base'], c['mid']))
