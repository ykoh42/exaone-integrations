package example

import org.springframework.ai.chat.client.ChatClient
import org.springframework.ai.openai.OpenAiChatOptions
import org.springframework.ai.tool.annotation.Tool
import org.springframework.boot.ApplicationRunner
import org.springframework.boot.autoconfigure.SpringBootApplication
import org.springframework.boot.runApplication
import org.springframework.context.annotation.Bean

@SpringBootApplication
class OrderAgentApplication {

    @Bean
    fun orderAgent(builder: ChatClient.Builder): ChatClient = builder
        .defaultOptions(
            OpenAiChatOptions.builder()
                .extraBody(mapOf("chat_template_kwargs" to mapOf("preserve_thinking" to true))),
        )
        .defaultSystem("You help customers check their order status. Use the order lookup tool for each order.")
        .defaultTools(OrderTools())
        .build()

    @Bean
    fun run(orderAgent: ChatClient) = ApplicationRunner {
        println(
            orderAgent.prompt()
                .user("What is the status of order A-123?")
                .call()
                .content(),
        )
    }
}

class OrderTools {
    @Tool(description = "Look up the shipping status of an order by its ID.")
    fun lookupOrder(orderId: String): String =
        if (orderId == "A-123") "Preparing for shipment" else "Order not found"
}

fun main(args: Array<String>) {
    runApplication<OrderAgentApplication>(*args)
}
