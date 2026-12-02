# haiku-router

Mod para Claude Code que manda las tareas fáciles a Haiku:

- Registra el subagente `haiku-router:facil` (modelo Haiku) para búsquedas, leer y resumir archivos, consultas rápidas, ediciones mecánicas y comandos simples.
- Añade reglas al prompt de sistema para que el modelo principal delegue lo fácil y haga él lo difícil.
- Fuerza `model: "haiku"` en los subagentes `Explore`, `claude-code-guide`, `web-fetch` y `facil` cuando no piden otro modelo.
- Muestra en la barra de estado cuántas tareas fueron a Haiku.

## Instalación

En el prompt de Claude Code:

```
/plugin install haiku-router --marketplace andresfelipemorenocortes-arch/videos
```

Desde una terminal:

```
claude plugin install haiku-router --marketplace andresfelipemorenocortes-arch/videos
```

En este repositorio ya viene activado por `.claude/settings.json`.
