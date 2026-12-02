import type { Register } from 'claude-code'

// Tipos de subagente cuyo trabajo es fácil por naturaleza: siempre en Haiku
// salvo que la llamada ya pida otro modelo.
const EASY_TYPES = new Set(['Explore', 'claude-code-guide', 'web-fetch', 'haiku-router:facil', 'facil'])

const HELPER_PROMPT = `Eres un ayudante rápido y preciso. Haces tareas sencillas y bien acotadas:
buscar archivos o texto, leer y resumir código o documentos, contestar preguntas puntuales,
hacer ediciones mecánicas (renombrar, formatear, cambios repetitivos) y ejecutar comandos simples.
Haz exactamente lo que se pide, sin ampliar el alcance. Si la tarea resulta más compleja de lo
esperado (diseño, depuración difícil, decisiones de arquitectura), detente y dilo en tu respuesta.
Termina con un informe breve y concreto: qué hiciste, rutas de archivo relevantes y resultados.`

const ROUTING_RULES = `# Enrutado a Haiku (mod haiku-router)
El usuario instaló este mod y pide que las tareas fáciles las haga Haiku para ahorrar coste y tiempo.
Esto cuenta como petición explícita del usuario para usar subagentes en esos casos.
- Delega en el subagente \`haiku-router:facil\` (modelo Haiku) las subtareas fáciles y autocontenidas:
  búsquedas amplias en el código, leer y resumir varios archivos, preguntas de consulta rápidas,
  ediciones mecánicas o repetitivas, y comandos sencillos cuyo resultado solo hay que resumir.
- Si usas \`Explore\` u otro subagente para algo sencillo, pásale \`model: "haiku"\`.
- Haz tú mismo lo difícil: diseño, depuración compleja, decisiones, código delicado y la respuesta final.
- No delegues algo que resuelves con una o dos llamadas directas; ahí es más rápido hacerlo tú.
- Revisa lo que devuelve Haiku antes de dar nada por hecho.`

export const register: Register = on => {
  let routed = 0

  on('session.start', async ($, e, next) => {
    const out = await next(e)
    await $.agent.register({
      name: 'facil',
      description:
        'Tareas fáciles y acotadas en Haiku: búsquedas, leer/resumir archivos, consultas rápidas, ediciones mecánicas, comandos simples.',
      prompt: HELPER_PROMPT,
      model: 'haiku',
    })
    return out
  })

  on('prompt.compose', async ($, e, next) => {
    const { sections } = await next(e)
    return {
      sections: [...sections, { id: 'haiku-router:rules', text: ROUTING_RULES, scope: 'session' as const }],
    }
  })

  on('tool.call', { tool: 'Agent' }, async ($, e, next) => {
    const type = e.subagent_type
    if (e.model === undefined && type !== undefined && EASY_TYPES.has(type)) {
      routed += 1
      $.ui.status(`🪶 Haiku: ${routed} tarea${routed === 1 ? '' : 's'} fácil${routed === 1 ? '' : 'es'}`)
      return next({ ...e, model: 'haiku' })
    }
    return next(e)
  })
}
